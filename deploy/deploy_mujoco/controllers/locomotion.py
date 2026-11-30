import os
import sys
import time

import mujoco
import numpy as np
import pygame
import torch

from utils.math_tools import get_gravity_orientation, shape_axis, slew_toward


# Réglages manette Xbox (conventions SDL/pygame Linux)
AX_LX, AX_LY, AX_RX = 0, 1, 3
AX_L2 = 2

BTN_STOP = 0      # A : arrêt doux (cible -> 0)
BTN_QUIT = 7      # Start : quitter proprement
BTN_FREIN = 2     # X : bascule frein de station anti-dérive (défaut ON)
BTN_RB = 5        # RB : bascule outrepasse gardien escaliers (défaut OFF)
DEADZONE = 0.15

RATE = np.array([3.0, 1.5, 4.0], dtype=np.float32)
DEFAULT_MAX_CMD = np.array([0.8, 0.5, 1.57], dtype=np.float32)

# Réglages caméra tête & gardien escaliers (opt-in via PAD_HEAD_CAM=1 pour préserver les FPS)
LIGNES_GARDIEN = [280, 300, 320, 340, 360, 380, 400]
CAM_X_CROP = 0.15
HEAD_CAM_ENABLED = os.environ.get("PAD_HEAD_CAM", "0") == "1"
CAM_VIEW = HEAD_CAM_ENABLED and (os.environ.get("PAD_CAM_VIEW", "1") != "0")

# Mode test escalier optionnel (PAD_STAIR_TEST=1)
STAIR_TEST_X0 = 3.0
STAIR_TEST_DEPTH = 0.30
STAIR_TEST_H = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40]
STAIR_TEST_Z0 = 0.78
STAIR_TEST = os.environ.get("PAD_STAIR_TEST", "0") == "1"
PAD_TEST_VX = float(os.environ.get("PAD_TEST_VX", "0.50"))
PAD_TEST_VY = float(os.environ.get("PAD_TEST_VY", "0.0"))
PAD_TEST_YAW = float(os.environ.get("PAD_TEST_YAW", "0.0"))


class _DummyPad:
    """Manette factice (PAD_ALLOW_NO_PAD=1) : toutes les entrées à 0 -> commande nulle."""

    def init(self) -> None:
        pass

    def get_name(self) -> str:
        return "dummy (aucune manette)"

    def get_numaxes(self) -> int:
        return 0

    def get_numbuttons(self) -> int:
        return 0

    def get_numhats(self) -> int:
        return 0

    def get_axis(self, _i: int) -> float:
        return 0.0

    def get_button(self, _i: int) -> bool:
        return False

    def get_hat(self, _i: int) -> tuple[int, int]:
        return (0, 0)


class LocomotionController:
    """
    Contrôleur complet de déplacement (50 Hz) :
      - Lecture manette Xbox (sticks + D-pad prioritaire + arrêt doux A/L2)
      - Frein de station avec ancrage monde (bouton X)
      - Gardien d'escaliers / dénivelés par caméra de profondeur (bouton RB)
      - Inférence policy RL (RPL ONNX 29 DDL ou TorchScript)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: dict,
        policy_path: str,
        xml_path: str,
        deploy_dir: str,
    ):
        self.model = model
        self.data = data
        self.config = config
        self.deploy_dir = deploy_dir

        self.simulation_dt = float(config["simulation_dt"])
        self.control_decimation = int(config["control_decimation"])
        self.control_dt = self.simulation_dt * self.control_decimation

        self.default_angles = np.array(config["default_angles"], dtype=np.float32)
        self.ang_vel_scale = float(config["ang_vel_scale"])
        self.dof_pos_scale = float(config["dof_pos_scale"])
        self.dof_vel_scale = float(config["dof_vel_scale"])
        self.action_scale = float(config["action_scale"])
        self.cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)
        self.num_actions = int(config["num_actions"])
        self.num_obs = int(config["num_obs"])
        self.max_cmd = np.array(config.get("max_cmd", DEFAULT_MAX_CMD), dtype=np.float32)
        self.obs_format = config.get("format", "motion")
        self.cam_name = config.get("camera_name", "d435i_rgb")

        self.quit_requested = False
        self.cmd = np.zeros(3, dtype=np.float32)
        self.target_cmd = np.zeros(3, dtype=np.float32)
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.obs = np.zeros(self.num_obs, dtype=np.float32)

        # Verrou manipulation : quand les bras sont verrouillés (JointArbiter.lock_arms_for_manip,
        # touche B), aucune commande de déplacement — seul l'accroupissement (hauteur) est actif.
        self.manip_lock = False
        self.cmd_height = float(config.get("default_cmd_height", 0.75))
        self.min_cmd_height = float(config.get("min_cmd_height", 0.40))
        self.max_cmd_height = float(config.get("max_cmd_height", 0.80))

        # M4.1 : source autonome optionnelle (pont ROS 2 m4_cmd_bridge). Le contrôleur
        # RPL reste l'unique exécutant ; la source fournit seulement des consignes vx/wz.
        self.autonomous_source = None
        self.auto_stand_settle_s = 1.0     # provisional : délai avant stance forcée (watchdog)
        self._auto_stand_pending_since = None
        self._auto_stand_forced_logged = False
        self._stand_forced = False
        # M5a : transition WALK->STAND explicite et réversible (chemin autonome
        # uniquement). cmd nulle soutenue auto_stand_ticks ticks (50 Hz) -> stance ;
        # toute cmd non nulle -> WALK immédiat. Hystérésis temporelle, configurable ;
        # le chemin watchdog reste le filet de sécurité (temps mural).
        self.auto_stand_eps = 1e-3
        self.auto_stand_ticks = 40         # provisional : 0.8 s à 50 Hz, à caractériser
        self._auto_zero_ticks = 0

        # Initialisation Manette
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            if os.environ.get("PAD_ALLOW_NO_PAD", "0") == "1":
                # Mode sans manette : pad factice (toutes les entrées à 0) -> cmd=0,
                # le robot reste en stance debout à l'équilibre, rien ne bouge.
                print("[PAD] Aucune manette — mode sans manette (PAD_ALLOW_NO_PAD=1) : stance seule, cmd=0.", flush=True)
                self.pad = _DummyPad()
            else:
                print("[PAD] ERREUR : aucune manette détectée. Vérifier : ls /dev/input/js*", flush=True)
                print("       (ou lancer avec PAD_ALLOW_NO_PAD=1 pour rester debout sans manette)", flush=True)
                sys.exit(1)
        else:
            self.pad = pygame.joystick.Joystick(0)
            self.pad.init()
        print(f"[PAD] {self.pad.get_name()} — {self.pad.get_numaxes()} axes, {self.pad.get_numbuttons()} boutons", flush=True)

        # Initialisation Policy + Spawn dans la scène
        self.rpl_lane = None
        self.policy = None
        if self.obs_format == "rpl":
            from rpl_lane import RplLane
            self.rpl_lane = RplLane(policy_path, config, model, data)
            _sxy = os.environ.get("PAD_SPAWN_XY", "").strip()
            if _sxy:
                spawn_xy = [float(v) for v in _sxy.split(",")]
            elif "rico_scene" in os.path.basename(xml_path):
                spawn_xy = [32.0, 0.0]
            else:
                spawn_xy = list(config.get("spawn_xy", [0.0, 0.0]))
            spawn_z = float(config.get("spawn_z", 0.78))
            self.rpl_lane.spawn(data, spawn_z, spawn_xy)
            print(f"[LOCO] Spawn robot dans la scène à xy={spawn_xy}, z={spawn_z}", flush=True)
        else:
            self.policy = torch.jit.load(policy_path)

        # État frein de station & événements
        self.frein_on = True
        self.frein_actif_prev = False
        self.a_x, self.a_y, self.yaw_a = 0.0, 0.0, 0.0
        self.prev_btn_x = False
        self.last_frein_status = -10.0

        self.prev_hat_label = "relâché"
        self.prev_btn_stop = False
        self.chute_signalee = False
        self.still_steps = 0
        self.last_drift_print = -10.0
        self.prev_d_min = float("nan")
        self.last_rot_warn = -10.0
        self.stair_next = 1

        # État caméra tête & gardien escaliers (opt-in via PAD_HEAD_CAM=1 pour préserver les FPS)
        self.cam_renderer = None
        if HEAD_CAM_ENABLED:
            try:
                self.cam_renderer = mujoco.Renderer(model, height=480, width=640)
            except Exception as e:
                print(f"[CAM] AVERTISSEMENT : Renderer indisponible ({e}) — téléop sans caméra tête.", flush=True)

        self.cam_slow_warned = False
        self.obstacle_alerted = False
        self.d_min = float("nan")
        self.d_flat: dict[int, float] = {}
        self.gardien_mode = "desactive"
        self.cap_vx = 0.60
        self.escalier_frames = 0
        self.escalier_sans = 0
        self.escalier_actif = False
        self.episode_cap_printed = False
        self.last_escalier_print = -10.0
        self.hist_tiers = {"gauche": [], "devant": [], "droite": []}
        self.esc_H_cm = 0
        self.esc_dir = "devant"
        self.gardien_outrepasse = STAIR_TEST
        self.prev_btn_rb = False
        self.cam_view_ok = True
        self.cam_win_created = False

        # P6.A : snapshot d'état corps (scalaires purs) pour /g1_pipeline/loco_state.
        # Calculé à 50 Hz dans step(), jamais MjData lu côté thread ROS.
        self.body_state: dict = {}
        # P6.A : geoms de collision des pieds — sous-arbres left/right_ankle_roll_link
        # (couvre les sphères dummy_lf_*/dummy_rf_* ET les geoms directs ; le
        # harnais M5a ne voyait que les geoms directs du pied droit).
        self._lfoot_gids = self._collect_foot_geoms("left_ankle_roll_link")
        self._rfoot_gids = self._collect_foot_geoms("right_ankle_roll_link")

        if STAIR_TEST:
            print("[TEST-MARCHES] Mode test escalier : gardien OUTREPASSÉ", flush=True)

        self._calibrate_head_camera()

    def _calibrate_head_camera(self) -> None:
        if self.cam_renderer is None:
            return
        try:
            mujoco.mj_forward(self.model, self.data)
            self.cam_renderer.update_scene(self.data, camera=self.cam_name)
            img = self.cam_renderer.render()
            calib_out = os.path.join(self.deploy_dir, "cam_calib.png")
            try:
                import cv2
                cv2.imwrite(calib_out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            except ImportError:
                from PIL import Image
                Image.fromarray(img).save(calib_out)
            print(f"[CAM] Calibration RGB OK : {calib_out} ({img.shape[1]}x{img.shape[0]})", flush=True)
        except Exception as e:
            print(f"[CAM] AVERTISSEMENT : calibration RGB échoue ({e}) — on continue.", flush=True)

        try:
            time.sleep(1.0)
            self.cam_renderer.update_scene(self.data, camera=self.cam_name)
            self.cam_renderer.enable_depth_rendering()
            depth0 = self.cam_renderer.render()
            self.cam_renderer.disable_depth_rendering()
            w0 = depth0.shape[1]
            c0, c1 = w0 // 4, 3 * w0 // 4
            for r in LIGNES_GARDIEN:
                vals = depth0[r, c0:c1]
                vals = vals[(vals > 0.3) & (vals < 5.0)]
                if vals.size > 0:
                    self.d_flat[r] = float(vals.min())
            n_inval = len(LIGNES_GARDIEN) - len(self.d_flat)
            if n_inval / len(LIGNES_GARDIEN) > 0.30:
                self.gardien_mode = "desactive"
                print(f"[GARDIEN] Calibration insuffisante ({n_inval}/{len(LIGNES_GARDIEN)}) — gardien DÉSACTIVÉ", flush=True)
            elif len(self.d_flat) > 0 and (max(self.d_flat.values()) - min(self.d_flat.values())) < 0.05:
                self.gardien_mode = "diagnostic"
                print("[GARDIEN] d_flat uniforme — mode DIAGNOSTIC", flush=True)
            else:
                self.gardien_mode = "normal"
                print(f"[GARDIEN] d_flat = { {r: round(v, 2) for r, v in self.d_flat.items()} } — mode NORMAL", flush=True)
        except Exception as e:
            self.gardien_mode = "desactive"
            print(f"[GARDIEN] AVERTISSEMENT : calibration sol échoue ({e}) — gardien désactivé.", flush=True)

    def _read_pad_to_target(self) -> np.ndarray:
        pygame.event.pump()
        if self.pad.get_numhats() > 0:
            hat = self.pad.get_hat(0)
            if hat != (0, 0):
                if hat == (0, 1):   return np.array([+0.5, 0.0, 0.0], dtype=np.float32)
                if hat == (0, -1):  return np.array([-0.4, 0.0, 0.0], dtype=np.float32)
                if hat == (1, 0):   return np.array([0.0, -0.4, 0.0], dtype=np.float32)
                if hat == (-1, 0):  return np.array([0.0, +0.4, 0.0], dtype=np.float32)
        try:
            ly = self.pad.get_axis(AX_LY)
            lx = self.pad.get_axis(AX_LX)
            rx = self.pad.get_axis(AX_RX)
        except pygame.error as e:
            print(f"[PAD] Axe indisponible ({e}) — cible zéro", flush=True)
            return np.zeros(3, dtype=np.float32)

        t = np.zeros(3, dtype=np.float32)
        t[0] = -shape_axis(ly, DEADZONE) * self.max_cmd[0]
        t[1] = -shape_axis(lx, DEADZONE) * self.max_cmd[1]
        t[2] = -shape_axis(rx, DEADZONE) * self.max_cmd[2]
        return t

    def _update_head_camera_and_guardian(self) -> None:
        if self.cam_renderer is None:
            return
        try:
            t_cam = time.time()
            self.cam_renderer.update_scene(self.data, camera=self.cam_name)
            rgb_frame = self.cam_renderer.render()
            self.cam_renderer.enable_depth_rendering()
            depth_frame = self.cam_renderer.render()
            self.cam_renderer.disable_depth_rendering()
            cam_ms = (time.time() - t_cam) * 1000.0
            if cam_ms > 20.0 and not self.cam_slow_warned:
                print(f"[CAM] AVERTISSEMENT : rendu {cam_ms:.1f} ms > 20 ms", flush=True)
                self.cam_slow_warned = True

            w_full = depth_frame.shape[1]
            x_crop = int(w_full * CAM_X_CROP)
            depth_c = depth_frame[:, x_crop : w_full - x_crop] if x_crop > 0 else depth_frame

            band = depth_c[360:420, depth_c.shape[1] // 3 : 2 * depth_c.shape[1] // 3]
            valid = band[(band > 0.55) & (band < 5.0)]
            if valid.size > 0:
                self.d_min = float(valid.min())

            if self.d_min < 0.8 and not self.obstacle_alerted:
                print(f"[CAM] OBSTACLE <0.8m (d_min={self.d_min:.2f} m)", flush=True)
                self.obstacle_alerted = True
            elif self.d_min >= 0.8:
                self.obstacle_alerted = False

            if not np.isnan(self.d_min) and not np.isnan(self.prev_d_min):
                if self.prev_d_min - self.d_min >= 0.3:
                    print(f"[CAM] Approche : d_min {self.prev_d_min:.2f}->{self.d_min:.2f} m", flush=True)
                elif self.d_min - self.prev_d_min >= 0.3:
                    print(f"[CAM] Dégagé : d_min={self.d_min:.2f} m", flush=True)
            self.prev_d_min = self.d_min

            if self.gardien_mode != "desactive":
                z_cam = float(self.data.qpos[2]) + 0.474
                w = depth_c.shape[1]
                tiers = [
                    (0, w // 3, "gauche"),
                    (w // 3, 2 * w // 3, "devant"),
                    (2 * w // 3, w, "droite"),
                ]
                H_third = {}
                dist_third = {}
                for c0, c1, nom in tiers:
                    H_t = 0.0
                    dist_t = 0.0
                    for r in LIGNES_GARDIEN:
                        if r not in self.d_flat:
                            continue
                        vals = depth_c[r, c0:c1]
                        vals = vals[(vals > 0.05) & (vals < 8.0)]
                        if vals.size == 0:
                            continue
                        d_r = float(np.median(vals))
                        d_ref = self.d_flat[r]
                        H = z_cam * (1.0 - d_r / d_ref) if d_r < d_ref else 0.0
                        dist = float(np.sqrt(max(d_ref * d_ref - z_cam * z_cam, 0.0)))
                        if 0.3 <= dist <= 2.2 and H > H_t:
                            H_t = H
                            dist_t = dist
                    self.hist_tiers[nom].append(H_t)
                    if len(self.hist_tiers[nom]) > 3:
                        self.hist_tiers[nom].pop(0)
                    H_third[nom] = float(np.median(self.hist_tiers[nom]))
                    dist_third[nom] = dist_t

                H_max = max(H_third.values())
                dir_H = max(H_third, key=H_third.get)
                self.esc_H_cm = int(round(H_max * 100))
                self.esc_dir = dir_H
                self.cap_vx = 0.30 if H_max >= 0.22 else 0.60

                if H_max >= 0.10:
                    self.escalier_frames += 1
                    self.escalier_sans = 0
                else:
                    self.escalier_sans += 1
                    self.escalier_frames = 0

                if not self.escalier_actif and self.escalier_frames >= 2:
                    self.escalier_actif = True
                    self.episode_cap_printed = False
                    self.last_escalier_print = time.time()
                    print(
                        f"[ESCALIER] Dénivelé ≈ {int(H_max * 100)} cm à {dist_third[dir_H]:.1f} m ({dir_H})",
                        flush=True,
                    )
                elif self.escalier_actif and H_max >= 0.10 and time.time() - self.last_escalier_print > 3.0:
                    self.last_escalier_print = time.time()
                    print(
                        f"[ESCALIER] Dénivelé ≈ {int(H_max * 100)} cm à {dist_third[dir_H]:.1f} m ({dir_H})",
                        flush=True,
                    )
                if self.escalier_actif and self.escalier_sans >= 2:
                    self.escalier_actif = False
                    print("[ESCALIER] Dégagé", flush=True)

            if CAM_VIEW and self.cam_view_ok:
                try:
                    import cv2
                    invalid = (depth_frame <= 0) | ~np.isfinite(depth_frame)
                    norm = np.clip(depth_frame / 5.0, 0.0, 1.0)
                    col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    col[invalid] = 0
                    view = np.hstack([cv2.resize(rgb_frame, (480, 360)), cv2.resize(col, (480, 360))])
                    if not self.cam_win_created:
                        cv2.namedWindow("G1-CAM", cv2.WINDOW_NORMAL)
                        self.cam_win_created = True
                    cv2.imshow("G1-CAM", view)
                    cv2.waitKey(1)
                except Exception as e:
                    self.cam_view_ok = False
                    print(f"[CAM] Vue stream désactivée ({e})", flush=True)
        except Exception as e:
            print(f"[CAM] Rendu échoue ({e}) — caméra désactivée.", flush=True)
            self.cam_renderer = None

    def nudge_height(self, delta: float) -> None:
        """Ajuste la hauteur cible du bassin (accroupissement) — utilisé en mode manipulation."""
        self.cmd_height = float(np.clip(self.cmd_height + delta, self.min_cmd_height, self.max_cmd_height))
        print(f"[MANIP] hauteur cible = {self.cmd_height:.2f} m", flush=True)

    def _collect_foot_geoms(self, root_name: str) -> list:
        """P6.A : geoms de collision du pied = sous-arbre du body `root_name`
        (dummy_lf_*/dummy_rf_* inclus). Retourne une liste d'indices de geoms."""
        m = self.model
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_name)
        if root < 0:
            print(f"[P6A] AVERTISSEMENT : body '{root_name}' absent — appuis non mesurables.", flush=True)
            return []
        members = {root}
        changed = True
        while changed:
            changed = False
            for b in range(m.nbody):
                if b not in members and m.body_parentid[b] in members:
                    members.add(b)
                    changed = True
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] in members]

    def _foot_contact_state(self, gids: list) -> tuple[int, float]:
        """P6.A : contacts pied-sol physiques — mjData.contact filtré sur les
        geoms du pied + force normale mj_contactForce (PAS le capteur <force>
        MJCF, qui n'est pas une mesure isolée pied-sol)."""
        if not gids:
            return 0, 0.0
        d = self.data
        n, fsum = 0, 0.0
        frc = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in gids or c.geom2 in gids:
                mujoco.mj_contactForce(self.model, d, i, frc)
                n += 1
                fsum += float(frc[0])
        return n, fsum

    def _snapshot_body_state(self) -> None:
        """P6.A : copie de scalaires (50 Hz) — dict remplacé en bloc, lu par le
        thread ROS via le callable loco_state du pont M3."""
        d = self.data
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        roll = float(np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)))
        sin_p = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
        pitch = float(np.arcsin(sin_p))
        nl, fl = self._foot_contact_state(self._lfoot_gids)
        nr, fr = self._foot_contact_state(self._rfoot_gids)
        self.body_state = {
            "body_z": float(d.qpos[2]),
            "roll": roll,
            "pitch": pitch,
            "wx": float(d.qvel[3]),
            "wy": float(d.qvel[4]),
            "wz": float(d.qvel[5]),
            "ncon_L": int(nl),
            "fz_L": float(fl),
            "ncon_R": int(nr),
            "fz_R": float(fr),
            # P6.B : le gardien est-il réellement opérationnel (calibré, non
            # outrepassé) ? Utilisé pour bloquer les missions autonomes tant
            # que la protection n'est pas confirmée.
            "guardian_active": bool(
                self.cam_renderer is not None
                and self.gardien_mode == "normal"
                and not self.gardien_outrepasse
            ),
        }

    def _apply_guardian_cap(self) -> None:
        """P6.B : plafonnement gardien escaliers — partagé par le chemin manuel
        ET le chemin autonome (auparavant l'action du gardien n'était appliquée
        que dans le chemin manuel : détection active en autonome mais jamais
        appliquée, cf. audit de conformité §2)."""
        if (
            self.escalier_actif
            and self.gardien_mode == "normal"
            and not self.gardien_outrepasse
            and self.target_cmd[0] > self.cap_vx
        ):
            self.target_cmd[0] = self.cap_vx
            if not self.episode_cap_printed:
                print(f"[GARDIEN] vx plafonné à {self.cap_vx:.2f} m/s (RB pour outrepasser)", flush=True)
                self.episode_cap_printed = True

    def set_autonomous_source(self, source) -> None:
        """M4.1 : attache la source autonome (pont ROS 2). Le contrôleur RPL reste
        l'unique exécutant ; la source ne fournit que des consignes vx/wz via une
        mailbox thread-safe, consommées par ce thread (jamais d'écriture ROS directe)."""
        self.autonomous_source = source
        self.auto_stand_settle_s = float(getattr(source, "stand_settle_s", 1.0))
        self.auto_stand_ticks = int(getattr(source, "auto_stand_ticks", self.auto_stand_ticks))

    def _autonomous_tick(self) -> bool:
        """Arbitrage manuel/autonome, évalué à chaque tick 50 Hz.

        Retourne True si ce tick est piloté par la source autonome.
        - Prise de contrôle manuelle : bouton A/L2 (arrêt doux) ou stick hors zone
          morte -> retour immédiat en mode manuel (déterministe, journalisé).
        - Watchdog expiré (temps mural monotone) : plus aucune réutilisation de la
          dernière commande ; cible = 0 puis STANCE forcée (rpl_lane stand=0) après
          un délai de stabilisation — un simple cmd_vel=0 ne suffit PAS à passer
          en stance (REPORT_STABILITY_INVESTIGATION.md §2).
        """
        src = self.autonomous_source
        if src is None or src.get_mode() != "autonomous":
            return False
        pygame.event.pump()
        stop_pressed = (self.pad.get_numbuttons() > BTN_STOP and self.pad.get_button(BTN_STOP)) \
            or self.pad.get_axis(AX_L2) > 0.5
        manual_input = self._read_pad_to_target()
        # M5d : la conduite manuelle UI (/cmd_vel_manual) est une entrée de
        # reprise au même titre que la manette (déterministe, journalisée).
        manual_ui = src.manual_snapshot()
        if manual_ui is not None and manual_ui["vx"] == 0.0 and manual_ui["wz"] == 0.0:
            manual_ui = None  # une commande UI nulle ne reprend pas la main
        if stop_pressed or float(np.max(np.abs(manual_input))) > 0.12 or manual_ui is not None:
            src.set_mode("manual")
            self.target_cmd[:] = 0.0
            # Intégration M5 : le frein n'a pas été évalué pendant la période
            # autonome — forcer un ré-ancrage à la pose courante au retour en
            # manuel (sinon l'ancre du démarrage, potentiellement à plusieurs
            # mètres, entraîne le robot en arrière, cf. /tmp/m5_sim7.log).
            self.frein_actif_prev = False
            print("[ARBITRE] Reprise de contrôle MANUELLE (manette) — mode manual.", flush=True)
            return False
        snap = src.snapshot()
        if snap.get("estop"):
            # /estop opérateur : la mailbox a déjà été purgée par le pont ;
            # aucune commande n'est transmise tant que l'estop est actif.
            self.target_cmd[:] = 0.0
            self._stand_forced = True
            return True
        if snap["watchdog_expired"]:
            self.target_cmd[:] = 0.0
            if self._auto_stand_pending_since is None:
                self._auto_stand_pending_since = time.monotonic()
                print(f"[ARBITRE] WATCHDOG expiré ({snap['last_cmd_age_s']:.1f} s sans commande) — arrêt autonome.", flush=True)
            self._stand_forced = (time.monotonic() - self._auto_stand_pending_since) >= self.auto_stand_settle_s
            if self._stand_forced and not self._auto_stand_forced_logged:
                print("[ARBITRE] STANCE forcée (arrêt watchdog stabilisé).", flush=True)
                self._auto_stand_forced_logged = True
        else:
            self._auto_stand_pending_since = None
            self._auto_stand_forced_logged = False
            self._stand_forced = False
            # vy non supporté par rpl_lane.step (forcé 0) : déjà rejeté par le pont.
            self.target_cmd[:] = [snap["vx"], 0.0, snap["wz"]]
            # M5a : transition WALK->STAND explicite et réversible — consigne
            # nulle soutenue -> stance (rpl_lane stand=0) après hystérésis
            # temporelle ; cmd non nulle -> WALK immédiat (latch one-way
            # historique contourné sur ce chemin, cf. §3.3 mission M5a).
            if float(np.max(np.abs(self.target_cmd))) < self.auto_stand_eps:
                self._auto_zero_ticks += 1
                if self._auto_zero_ticks >= self.auto_stand_ticks:
                    self._stand_forced = True
                    if not self._auto_stand_forced_logged:
                        print("[ARBITRE] Consigne nulle soutenue -> STAND explicite.", flush=True)
                        self._auto_stand_forced_logged = True
            else:
                self._auto_zero_ticks = 0
                self._stand_forced = False
        # Intégration M5 : tick autonome -> le frein sera ré-évalué (et
        # ré-ancré à la pose courante) au prochain retour en manuel.
        self.frein_actif_prev = False
        # P6.B : la protection escaliers native (détection head-cam déjà
        # active dans step() dans les deux modes) s'applique désormais aussi
        # en autonome — l'action (plafonnement vx) était auparavant limitée
        # au chemin manuel.
        self._apply_guardian_cap()
        return True

    def _manual_input_step(self) -> None:
        """Chemin manuel natif (inchangé) : manette, frein de station, gardien escaliers,
        verrou manipulation. Écrit self.target_cmd ; le slew est fait par step()."""
        d = self.data

        # P6.D : estop prioritaire sur TOUTE entrée manuelle. Le pont M4
        # repasse en mode manual sur /estop -> la branche estop du chemin
        # autonome n'est jamais atteinte ; sans ce bloc, l'estop en marche
        # laissait le latch WALK actif (cmd 0 + frein PD, jamais stance).
        # Comportement : cible 0 + stance explicite tant que l'estop est
        # actif ; à la relâche, retour aux entrées manuelles avec
        # ré-ancrage du frein (le frein n'a pas été évalué pendant l'estop).
        src = self.autonomous_source
        estop_now = bool(src.snapshot().get("estop")) if src is not None else False
        estop_prev = getattr(self, "_estop_prev", False)
        self._estop_prev = estop_now
        if estop_now:
            self.target_cmd[:] = 0.0
            self._stand_forced = True
            return
        if estop_prev and not estop_now:
            self._stand_forced = False
            self.frein_actif_prev = False
            print("[ESTOP] Relâché — retour aux entrées manuelles (frein ré-ancré).", flush=True)

        stop_pressed = (self.pad.get_numbuttons() > BTN_STOP and self.pad.get_button(BTN_STOP)) \
            or self.pad.get_axis(AX_L2) > 0.5
        if stop_pressed:
            self.target_cmd[:] = 0.0
        else:
            self.target_cmd[:] = self._read_pad_to_target()

        if STAIR_TEST:
            self.target_cmd[:] = [PAD_TEST_VX, PAD_TEST_VY, PAD_TEST_YAW]
        else:
            # M5d : conduite manuelle UI en repli — la manette native reste
            # prioritaire (pad factice ou neutre -> commande UI appliquée) ;
            # l'estop bloque toute commande (manual_snapshot() -> None).
            src = self.autonomous_source
            ui_cmd = src.manual_snapshot() if src is not None else None
            if ui_cmd is not None and float(np.max(np.abs(self.target_cmd))) < 1e-6 \
                    and not stop_pressed:
                self.target_cmd[:] = [ui_cmd["vx"], 0.0, ui_cmd["wz"]]

        # Frein de station avec ancrage monde + gardien escaliers
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        vx_b = np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1]
        vy_b = -np.sin(yaw) * d.qvel[0] + np.cos(yaw) * d.qvel[1]

        if not self.frein_on:
            frein_actif = False
        elif not self.frein_actif_prev:
            frein_actif = bool(np.all(np.abs(self.target_cmd) < 0.05))
        else:
            frein_actif = not bool(np.any(np.abs(self.target_cmd) > 0.12))

        if frein_actif and not self.frein_actif_prev:
            self.a_x, self.a_y = float(d.qpos[0]), float(d.qpos[1])
            self.yaw_a = yaw
            self.last_frein_status = time.time()
            print(f"[FREIN] Actif — ancre=({self.a_x:.2f},{self.a_y:.2f})", flush=True)
        elif not frein_actif and self.frein_actif_prev:
            print("[FREIN] Inactif", flush=True)
        self.frein_actif_prev = frein_actif

        if frein_actif:
            dx = d.qpos[0] - self.a_x
            dy = d.qpos[1] - self.a_y
            e_x = np.cos(yaw) * dx + np.sin(yaw) * dy
            e_y = -np.sin(yaw) * dx + np.cos(yaw) * dy
            e_yaw = (yaw - self.yaw_a + np.pi) % (2.0 * np.pi) - np.pi
            self.target_cmd[:] = [
                np.clip(-0.5 * e_x - 0.35 * vx_b, -0.15, 0.15),
                np.clip(-0.5 * e_y - 0.35 * vy_b, -0.15, 0.15),
                np.clip(-0.8 * e_yaw - 0.25 * d.qvel[5], -0.20, 0.20),
            ]
        else:
            # P6.B : même plafonnement gardien que le chemin autonome (logique partagée).
            self._apply_guardian_cap()

        if frein_actif and time.time() - self.last_frein_status > 5.0:
            ecart = float(np.hypot(self.a_x - d.qpos[0], self.a_y - d.qpos[1]))
            print(f"[FREIN] Écart ancre = {ecart:.3f} m", flush=True)
            self.last_frein_status = time.time()

        btn_x = self.pad.get_numbuttons() > BTN_FREIN and self.pad.get_button(BTN_FREIN)
        if btn_x and not self.prev_btn_x:
            self.frein_on = not self.frein_on
            print(f"[FREIN] {'ON' if self.frein_on else 'OFF'} (bouton X)", flush=True)
        self.prev_btn_x = btn_x

        # Verrou manipulation (bras verrouillés) : aucun déplacement, le robot reste en
        # stance à sa position courante ; seul l'accroupissement (cmd_height) est actif.
        if self.manip_lock:
            self.target_cmd[:] = 0.0

    def step(self, counter: int) -> np.ndarray:
        """Exécuté à 50 Hz. Retourne le vecteur target_dof_pos (29 DDL)."""
        d = self.data

        if self.pad.get_numbuttons() > BTN_QUIT and self.pad.get_button(BTN_QUIT):
            print("[SCRIPT] BTN_QUIT -> arrêt propre", flush=True)
            self.quit_requested = True

        # M4.1 : arbitrage manuel/autonome. En autonome, target_cmd vient de la
        # source autonome (mailbox thread-safe, clamp + watchdog) ; sinon chemin
        # manuel natif (manette + frein + gardien), inchangé.
        if not self._autonomous_tick():
            self._manual_input_step()

        # P6.A : snapshot d'état corps (scalaires) à 50 Hz pour le gating de
        # capture — contacts des deux pieds, attitude, hauteur, gyro.
        self._snapshot_body_state()

        self.cmd[:] = slew_toward(self.cmd, self.target_cmd, RATE, self.control_dt)

        # Inférence policy RL
        if self.obs_format == "rpl":
            if self.manip_lock:
                # mode manipulation : stance forcée (stand=0 -> vx/wz annulés par la lane),
                # seule la hauteur (accroupissement) reste commandable
                target_dof_pos = self.rpl_lane.step(d, self.cmd, base_height=self.cmd_height, stand=0)
            elif self._stand_forced:
                # M4.1 : stance EXPLICITE après expiration du watchdog (un cmd_vel=0
                # ne suffit pas : verrou STAND->WALK unidirectionnel, cf.
                # REPORT_STABILITY_INVESTIGATION.md §2).
                target_dof_pos = self.rpl_lane.step(d, self.cmd, stand=0)
            else:
                target_dof_pos = self.rpl_lane.step(d, self.cmd)
            self.action = self.rpl_lane.last_action[0]
        else:
            qj = (d.qpos[7 : 7 + self.num_actions] - self.default_angles) * self.dof_pos_scale
            dqj = d.qvel[6 : 6 + self.num_actions] * self.dof_vel_scale
            omega = d.qvel[3:6] * self.ang_vel_scale
            period = 0.8
            phase = ((counter * self.simulation_dt) % period) / period
            self.obs[:3] = omega
            self.obs[3:6] = get_gravity_orientation(d.qpos[3:7])
            self.obs[6:9] = self.cmd * self.cmd_scale
            self.obs[9 : 9 + self.num_actions] = qj
            self.obs[9 + self.num_actions : 9 + 2 * self.num_actions] = dqj
            self.obs[9 + 2 * self.num_actions : 9 + 3 * self.num_actions] = self.action
            self.obs[9 + 3 * self.num_actions : 9 + 3 * self.num_actions + 2] = np.array(
                [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
            )
            self.action = self.policy(torch.from_numpy(self.obs).unsqueeze(0)).detach().numpy().squeeze()
            target_dof_pos = self.action * self.action_scale + self.default_angles

        # Caméra tête à 10 Hz
        if counter % (self.control_decimation * 5) == 0:
            self._update_head_camera_and_guardian()

        # Prints événementiels & diagnostic 1 Hz
        self._log_events(counter)
        return target_dof_pos

    def _log_events(self, counter: int) -> None:
        d = self.data
        hat_now = self.pad.get_hat(0) if self.pad.get_numhats() > 0 else (0, 0)
        hat_label = {(0, 1): "haut", (0, -1): "bas", (1, 0): "droite", (-1, 0): "gauche"}.get(
            hat_now, "relâché" if hat_now == (0, 0) else "autre"
        )
        if hat_label != self.prev_hat_label:
            print(
                f"[PAD] D-pad {hat_label} -> target=[{self.target_cmd[0]:+.2f},{self.target_cmd[1]:+.2f},{self.target_cmd[2]:+.2f}]",
                flush=True,
            )
            self.prev_hat_label = hat_label

        btn_stop_now = (self.pad.get_numbuttons() > BTN_STOP and self.pad.get_button(BTN_STOP)) \
            or self.pad.get_axis(AX_L2) > 0.5
        if btn_stop_now and not self.prev_btn_stop:
            print("[PAD] A/L2 -> arrêt doux", flush=True)
        self.prev_btn_stop = btn_stop_now

        if d.qpos[2] < 0.40 and not self.chute_signalee:
            print(f"[CHUTE] z={d.qpos[2]:.2f} m — LE ROBOT EST TOMBÉ", flush=True)
            self.chute_signalee = True
        elif d.qpos[2] > 0.60:
            self.chute_signalee = False

        if np.all(self.target_cmd == 0):
            self.still_steps += 1
        else:
            self.still_steps = 0
        v_meas = float(np.hypot(d.qvel[0], d.qvel[1]))
        if self.still_steps * self.control_dt > 2.0 and v_meas > 0.15 and time.time() - self.last_drift_print > 5.0:
            print(f"[DÉRIVE] v=[{d.qvel[0]:+.2f},{d.qvel[1]:+.2f}] m/s", flush=True)
            self.last_drift_print = time.time()

        if abs(self.cmd[2]) > 1.0 and not np.isnan(self.d_min) and self.d_min < 2.0 and time.time() - self.last_rot_warn > 3.0:
            print(f"[ATTENTION] Rotation rapide wz={self.cmd[2]:+.2f} rad/s à {self.d_min:.2f} m", flush=True)
            self.last_rot_warn = time.time()

        btn_rb = self.pad.get_numbuttons() > BTN_RB and self.pad.get_button(BTN_RB)
        if btn_rb and not self.prev_btn_rb:
            self.gardien_outrepasse = not self.gardien_outrepasse
            print(f"[GARDIEN] {'OUTREPASSÉ' if self.gardien_outrepasse else 'réarmé'}", flush=True)
        self.prev_btn_rb = btn_rb

        if STAIR_TEST:
            while self.stair_next <= len(STAIR_TEST_H) and d.qpos[0] > STAIR_TEST_X0 + STAIR_TEST_DEPTH * self.stair_next:
                h_cm = STAIR_TEST_H[self.stair_next - 1] * 100
                z_att = sum(STAIR_TEST_H[: self.stair_next]) + STAIR_TEST_Z0
                print(
                    f"[TEST-MARCHES] Marche {self.stair_next} (h={h_cm:.1f} cm, z attendu ≈ {z_att:.2f}) franchie, x={d.qpos[0]:.2f}, z={d.qpos[2]:.2f}",
                    flush=True,
                )
                self.stair_next += 1

        if (counter // self.control_decimation) % 50 == 0:
            print(
                f"[LOCO t={counter * self.simulation_dt:5.1f}s] "
                f"pos=({d.qpos[0]:+.1f},{d.qpos[1]:+.1f},{d.qpos[2]:.2f}) "
                f"cmd=[{self.cmd[0]:+.2f},{self.cmd[1]:+.2f},{self.cmd[2]:+.2f}] "
                f"v=[{d.qvel[0]:+.2f},{d.qvel[1]:+.2f}] "
                f"esc={self.esc_H_cm:+d}cm({self.esc_dir}) "
                f"d_min={self.d_min:.2f}m",
                flush=True,
            )

    def close(self) -> None:
        pygame.quit()
        if CAM_VIEW:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass