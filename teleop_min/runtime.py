# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4
#   deploy/deploy_real/runtime.py — adapté pour teleop_min autonome : aucun changement
#   d'interface, ajout de x_end/y_end dans les stats (métrique dx des gates G1/G2).
# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/runtime.py).
# RÈGLE ABSOLUE 2 : ce fichier ne contient AUCUN import mujoco ni unitree_sdk2.
# Tout backend est injecté via backend.Backend (read_state/write_cmd/advance).
# La policy est injectée via policy_homie.HomiePolicy (interface dicts), les gains
# kps/kds 29 DDL sont passés par l'appelant (issus des configs du repo, cf. mapping.md).
"""Runtime réel backend-agnostique (M1.7).

Boucle unique, 3 backends possibles (MuJoCo / mock / DDS) :
  - policy 50 Hz   : obs homie (456) -> 12 actions jambes -> cible 29 DDL
                     (12 jambes pilotées, 17 moteurs taille+bras TENUS sur la pose par défaut)
  - writer 500 Hz : PD kp/kd sur les 29 moteurs, cible TENTUE entre les ticks policy
  - téléop        : consignes (vx, vy, wz) clampées SANS RECAL :
                     vx ∈ [0.0, 0.3]  (AUCUN recul possible), vy ∈ [-0.3, 0.3],
                     wz ∈ [-0.8, 0.8]  (§9 : bornes partagées limits.py)
  - watchdogs     : silence manette > 0.1 s -> consignes zéro ;
                     perte lowstate -> tenue de la dernière cible 0.5 s puis consignes
                     zéro (stance) et stop.
"""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from backend import G1_NUM_MOTOR, make_damping_cmd, make_lowcmd
from limits import VX_MAX, VX_MIN, VY_MAX, VY_MIN, WZ_MAX, WZ_MIN  # §9 : bornes partagées

# Seuils de chute identiques aux tests M1 headless (test_all_moves_headless.py) :
#   z < 0.30 m ou |roll| > 0.8 ou |pitch| > 0.8  -> chute
FALL_Z = 0.30
FALL_RP = 0.8
RAMP_S = 3.0    # §4 révisé : rampe UNIQUEMENT avec --ramp-suspendu (robot suspendu, pieds décollés)
STAB_S = 2.0    # §4 révisé : stabilisation à vitesse nulle avant d'accepter la manette
POSE_OK_RAD = 0.15   # §4 révisé : écart max |q_mesuré - défaut| pour démarrer sans rampe
                     # valeur provisoire, à calibrer par la mesure réelle en C1
BIT_L2, BIT_B = 5, 9   # §6 : octets 2-3 de wireless_remote (même codage que le garde)


@dataclass
class RuntimeConfig:
    write_dt: float = 0.002            # 500 Hz writer (simulation_dt config homie)
    policy_decimation: int = 10        # 500 Hz / 10 = 50 Hz policy
    vx_min: float = VX_MIN             # §9 : PAS DE RECUL, bornes partagées limits.py
    vx_max: float = VX_MAX             # 0,3 m/s
    vy_min: float = VY_MIN             # -0,3
    vy_max: float = VY_MAX             # 0,3
    wz_min: float = WZ_MIN             # -0,8 (inchangé)
    wz_max: float = WZ_MAX             # 0,8
    pad_silence_s: float = 0.10        # watchdog manette
    lowstate_hold_s: float = 0.5       # tenue après perte lowstate, puis amorti + fin (§2)
    start_wait_max_s: float = 10.0     # §2 : délai max d'attente du premier lowstate
    ramp_suspendu: bool = False        # §4 révisé : rampe 3 s UNIQUEMENT si robot suspendu (--ramp-suspendu)
    base_height: float = 0.74          # height_cmd homie (config homie_lane_43dof.yaml)
    # Slew des consignes (mêmes taux que le harness validé M1, source :
    # deploy/deploy_mujoco/controllers/locomotion.py RATE = [3.0, 1.5, 4.0] /s)
    slew_rate: tuple = (3.0, 1.5, 4.0)
    log_path: str = ""
    log_every_policy_tick: bool = True


def slew_toward(cmd: np.ndarray, target: np.ndarray, rate, dt: float) -> np.ndarray:
    """Rampe de consigne bornée par axe — identique à utils.math_tools.slew_toward
    (deploy/deploy_mujoco, lu en lecture seule) : évite les à-coups d'arrêt/transition."""
    delta = np.clip(target - cmd, -np.asarray(rate) * dt, np.asarray(rate) * dt)
    return cmd + delta


def quat_to_rpy(q) -> tuple[float, float, float]:
    """Quaternion w,x,y,z -> (roll, pitch, yaw)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class Runtime:
    """Un seul cerveau pour les 3 backends. Ne connaît que des dicts (backend.py)."""

    def __init__(self, backend, policy, teleop, kps29, kds29, config: RuntimeConfig):
        self.backend = backend
        self.policy = policy
        self.teleop = teleop
        self.cfg = config
        self.kps = np.asarray(kps29, dtype=np.float64).reshape(G1_NUM_MOTOR)
        self.kds = np.asarray(kds29, dtype=np.float64).reshape(G1_NUM_MOTOR)
        self.target = np.zeros(G1_NUM_MOTOR, dtype=np.float64)  # tenue entre ticks policy
        self.cmd = np.zeros(3, dtype=np.float64)                # consigne clampée
        self.tick = 0
        self.events: list[str] = []
        self._lowstate_lost_since: float | None = None
        self._started = False              # §2 : premier lowstate reçu
        self.stop_flag = {"flag": False}   # §6 : arrêt demandé (signal / bouton manette)
        self.q_start: np.ndarray | None = None   # §4 : pose mesurée au 1er lowstate
        self._policy_started = False             # §4 : reset fait au 1er tick utile
        self._pose_refusee = False               # §4 révisé : d >= POSE_OK_RAD sans --ramp-suspendu
        self._pad_silent_since: float | None = None
        self._pad_last_spoke: float | None = None
        self._csv_f = None
        self._csv_w = None
        if config.log_path:
            os.makedirs(os.path.dirname(config.log_path), exist_ok=True)
            self._csv_f = open(config.log_path, "w", newline="")
            self._csv_w = csv.writer(self._csv_f)
            self._csv_w.writerow([
                "t", "tick", "vx_cmd", "vy_cmd", "wz_cmd", "vx_raw", "vy_raw", "wz_raw",
                "pad_alive", "lowstate_ok", "x", "y", "z", "roll", "pitch", "yaw",
                "fallen", "event",
            ])

    # ------------------------------------------------------------------ helpers
    def _clamp_cmd(self, raw) -> np.ndarray:
        """Clamp SANS RECAL : vx ∈ [0, 0.3], vy ∈ [-0.3, 0.3], wz ∈ [-0.8, 0.8] (§9)."""
        c = self.cfg
        return np.array([
            float(np.clip(raw[0], c.vx_min, c.vx_max)),
            float(np.clip(raw[1], c.vy_min, c.vy_max)),
            float(np.clip(raw[2], c.wz_min, c.wz_max)),
        ], dtype=np.float64)

    def _event(self, msg: str, now: float) -> None:
        line = f"t={now:.3f}s {msg}"
        self.events.append(line)
        print(f"[RUNTIME] {line}", flush=True)

    # ------------------------------------------------------------------ boucle
    def run(self, duration_s: float) -> dict:
        """Boucle principale, cadencée par le backend (temps sim déterministe en MuJoCo).

        Retourne les stats de la run (pour la campagne de preuve P1-P4).
        """
        cfg = self.cfg
        decim = cfg.policy_decimation
        zmin = 1e9
        rpmax = 0.0
        fallen = False
        fall_t = None
        pad_zero_latency = None   # P4 : silence écoulée quand les consignes passent à zéro
        x0 = y0 = yaw0 = None
        x_end = y_end = None
        t_end = duration_s
        t0 = None   # §3 : base de temps relative au lancement du runtime
        while True:
            state = self.backend.read_state()
            raw_t = float(state["t"]) if state is not None else None
            if raw_t is not None and t0 is None:
                t0 = raw_t
            now = (raw_t - t0) if (raw_t is not None and t0 is not None) else (self.tick * cfg.write_dt)
            if now >= t_end:
                break
            if getattr(self.backend, "should_stop", False):  # ex. fenêtre --view fermée
                self._event("arrêt demandé par le backend (fenêtre fermée)", now)
                break
            if self.stop_flag["flag"]:       # §6 : signal SIGINT/SIGTERM/SIGHUP
                self._event("arrêt demandé (signal)", now)
                break
            if not self.backend.is_active():   # §14 : le garde s'est arrêté -> fin
                raison = getattr(getattr(self.backend, "garde", None), "raison", None)
                self._event(f"backend inactif (garde arrêté) raison={raison!r} -> fin", now)
                break
            if getattr(self.teleop, "stop_requested", False):  # §6 : bouton stop manette
                self._event("arrêt manette (bouton stop) -> amorti, fin", now)
                break
            rk = int(state.get("remote_keys", 0)) if state is not None else 0
            if rk & (1 << BIT_L2) and rk & (1 << BIT_B):       # §6 : L2+B télécommande Unitree
                self._event("L2+B télécommande -> arrêt d'urgence", now)
                break

            # --- watchdog lowstate : perte -> tenue puis stop
            lowstate_ok = state is not None
            if not lowstate_ok:
                if self._lowstate_lost_since is None:
                    self._lowstate_lost_since = now
                    self._event("LOWSTATE PERDU -> tenue de la cible", now)
                held = now - self._lowstate_lost_since
                if held > cfg.lowstate_hold_s:
                    self.cmd[:] = 0.0
                    self._event(f"LOWSTATE PERDU > {cfg.lowstate_hold_s}s -> amorti, fin", now)
                    break
            else:
                self._started = True
                if self._lowstate_lost_since is not None:
                    self._event("lowstate rétabli", now)
                self._lowstate_lost_since = None

            # --- téléop + watchdog silence manette (> 0.1 s -> consignes zéro)
            raw, t_pad = self.teleop.read(now)
            pad_alive = lowstate_ok and (now - t_pad) <= cfg.pad_silence_s
            if pad_alive:
                self._pad_last_spoke = t_pad
            if not pad_alive and self._pad_silent_since is None:
                self._pad_silent_since = now
                self._event("SILENCE MANETTE > 0.1 s -> consignes zéro", now)
            if self._pad_silent_since is not None and pad_alive:
                self._pad_silent_since = None
            if not pad_alive:
                raw = (0.0, 0.0, 0.0)
                # latence = silence écoulée au moment où les consignes passent à zéro
                if pad_zero_latency is None and self._pad_last_spoke is not None:
                    pad_zero_latency = now - self._pad_last_spoke
                self.cmd[:] = 0.0  # watchdog : consignes zéro IMMÉDIAT (pas de slew)
            else:
                # consigne clampée puis slew (mêmes taux que le harness M1)
                self.cmd[:] = slew_toward(self.cmd, self._clamp_cmd(raw), cfg.slew_rate,
                                          cfg.write_dt)

            # --- §4 révisé : au 1er lowstate, d = max|q_mesuré - défaut| (ordre DDS 0..28).
            # d < POSE_OK_RAD -> démarrage direct (policy dès le 1er tick utile, cmd=0
            # pendant STAB_S). d >= POSE_OK_RAD -> REFUS sans --ramp-suspendu (robot debout
            # au sol : une rampe sans policy le ferait tomber). Rampe 3 s seulement si
            # --ramp-suspendu (robot entièrement suspendu, pieds décollés).
            if lowstate_ok:
                if self.q_start is None:
                    self.q_start = np.asarray(state["joint_q"], dtype=np.float64).copy()
                    d = float(np.abs(self.q_start - self.policy.lane.default_angles).max())
                    if not cfg.ramp_suspendu and d >= POSE_OK_RAD:
                        self._event(f"pose trop éloignée de la pose par défaut (d={d:.3f} rad) : "
                                    f"placer le robot dans la pose par défaut, ou relancer avec "
                                    f"--ramp-suspendu SI le robot est entièrement suspendu, "
                                    f"pieds décollés", now)
                        self._pose_refusee = True
                        break   # aucune commande n'est lancée
                    if cfg.ramp_suspendu:
                        self._event("rampe appliquée (robot déclaré suspendu)", now)
                    else:
                        self._event(f"pose OK (d={d:.3f}), démarrage direct", now)
                if cfg.ramp_suspendu and now < RAMP_S:
                    a = now / RAMP_S
                    self.target[:] = (1 - a) * self.q_start + a * self.policy.lane.default_angles
                    self.cmd[:] = 0.0
                elif not self._policy_started:
                    self.policy.reset(state, self.cmd, base_height=cfg.base_height)
                    self._policy_started = True
                elif now < STAB_S:
                    if self.tick % decim == 0:
                        self.target[:] = self.policy.step(state, self.cmd, base_height=cfg.base_height)
                    self.cmd[:] = 0.0
                elif self.tick % decim == 0:
                    self.target[:] = self.policy.step(state, self.cmd, base_height=cfg.base_height)

            # --- writer 500 Hz : PD dans le MOTEUR (§1) : tau=0 côté PC, la loi
            # kp*(q_des-q)+kd*(dq_des-dq)+tau est calculée par le driver (réel) ou
            # à chaque mj_step (sim, voir adapter_mujoco.advance)
            if lowstate_ok:
                cmd = make_lowcmd()
                cmd["q"] = self.target.astype(np.float32)
                cmd["dq"] = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
                cmd["tau"] = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
                cmd["kp"] = self.kps.astype(np.float32)
                cmd["kd"] = self.kds.astype(np.float32)
                cmd["mode_machine"] = int(state.get("mode_machine", 0))
                self.backend.write_cmd(cmd)
            else:
                # §2 : rien n'est publié avant le premier lowstate (attente bornée) ;
                # lowstate perdu ensuite -> commande d'amorti
                if not self._started:
                    if now > cfg.start_wait_max_s:
                        self._event(f"aucun lowstate après {cfg.start_wait_max_s:.0f} s -> abandon", now)
                        break
                    self.backend.advance(cfg.write_dt)
                    self.tick += 1
                    continue
                self.backend.write_cmd(make_damping_cmd())

            self.backend.advance(cfg.write_dt)
            self.tick += 1

            # --- métriques / log
            if lowstate_ok:
                z = float(state["base_pos"][2])
                roll, pitch, yaw = quat_to_rpy(state["base_quat"])
                gyro = float(np.linalg.norm(state["imu_gyroscope"]))
                has_z = bool(state.get("has_base_pos", True))  # §7 : z non mesuré en DDS réel
                if has_z:
                    zmin = min(zmin, z)
                rpmax = max(rpmax, abs(roll), abs(pitch))
                if x0 is None:
                    x0, y0, yaw0 = float(state["base_pos"][0]), float(state["base_pos"][1]), yaw
                x_end, y_end = float(state["base_pos"][0]), float(state["base_pos"][1])
                # §7 : critère de chute sans z en réel (has_base_pos False) + gyro
                if ((has_z and z < FALL_Z) or abs(roll) > FALL_RP or abs(pitch) > FALL_RP
                        or gyro > 6.0):
                    if not fallen:
                        fallen = True
                        fall_t = now
                        self._event(f"CHUTE z={z:.3f} roll={roll:+.2f} pitch={pitch:+.2f} "
                                    f"gyro={gyro:.2f}", now)
                        break   # §7 : arrêt (amorti via shutdown() du finally)
                if self._csv_w is not None and self.tick % decim == 0:
                    self._csv_w.writerow([
                        f"{now:.3f}", self.tick,
                        f"{self.cmd[0]:+.4f}", f"{self.cmd[1]:+.4f}", f"{self.cmd[2]:+.4f}",
                        f"{raw[0]:+.4f}", f"{raw[1]:+.4f}", f"{raw[2]:+.4f}",
                        int(pad_alive), int(lowstate_ok),
                        f"{state['base_pos'][0]:+.4f}", f"{state['base_pos'][1]:+.4f}", f"{z:.4f}",
                        f"{roll:+.4f}", f"{pitch:+.4f}", f"{yaw:+.4f}",
                        int(fallen), self.events[-1].split(" ", 1)[1] if self.events else "",
                    ])
                    self._csv_f.flush()

        stats = {
            "ticks": self.tick,
            "sim_time_s": self.tick * cfg.write_dt,
            "fallen": fallen,
            "fall_t": fall_t,
            "z_min": zmin if zmin < 1e8 else None,
            "rp_max": rpmax,
            "x0": x0, "y0": y0, "yaw0": yaw0,
            "x_end": x_end, "y_end": y_end,
            "pad_zero_latency_s": pad_zero_latency,
            "pose_refusee": self._pose_refusee,   # §4 révisé : code retour 2
            "events": list(self.events),
        }
        if self._csv_f is not None:
            self._csv_f.close()
        return stats

    def shutdown(self, duree: float = 1.0) -> None:
        """§6/§14 : amorti (~1 s) même sur exception. En mode DDS (garde présent) on
        n'envoie RIEN : close() -> garde.fermer() fait l'amorti de 1 s du garde."""
        if getattr(self.backend, "garde", None) is not None:
            return
        fin = time.monotonic() + duree
        while time.monotonic() < fin:
            self.backend.write_cmd(make_damping_cmd())
            time.sleep(self.cfg.write_dt)

    def close(self) -> None:
        if self._csv_f is not None:
            self._csv_f.close()
        self.backend.close()
