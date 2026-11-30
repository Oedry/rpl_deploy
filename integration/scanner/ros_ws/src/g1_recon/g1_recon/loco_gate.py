"""loco_gate.py — P6.A : porte de sécurité pour l'acquisition RGB-D.

Une capture n'est autorisée que si l'état locomotion publié par le
simulateur RPL (topic /g1_pipeline/loco_state, JSON String du pont M3)
confirme, sur toute la fenêtre de stabilisation :

  - un état STAND confirmé par le contrôleur (stand_command == 0.0 issu de
    rpl_lane / stand_forced), jamais déduit d'un cmd_vel nul ;
  - une attitude (roll/pitch), une hauteur de bassin et un gyroscope dans
    des tolérances MESURÉES (batterie M5a char_rep1-3, segments de stance
    stabilisée >= 1 s) — provenance documentée dans scan.yaml ;
  - des appuis des pieds confirmés par des mesures physiques fiables :
    contacts mjData.contact des geoms des deux pieds + force normale
    mj_contactForce strictement positive (existence d'appui, aucun seuil
    numérique inventé) ;
  - une fraîcheur de l'état locomotion (âge mural) dans la limite configurée.

Règle fail-safe : tout seuil absent (null) ou tout champ manquant du
message provoque un refus de capture ("threshold uncharacterized" /
"missing field"), jamais un passage silencieux.

Module pur (stdlib uniquement), testable indépendamment de l'UI et de ROS.
"""

from __future__ import annotations

import time
from collections import deque

__all__ = ["LocoGate"]


class LocoGate:
    """Porte d'autorisation de capture alimentée par /g1_pipeline/loco_state."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        # Fraîcheur murale de l'état locomotion (PROVISOIRE : opérationnel,
        # pas une limite physique).
        self.max_loco_age_s = float(cfg.get("max_loco_age_s", 1.0))
        self.require_stand = bool(cfg.get("require_stand", True))
        attitude = cfg.get("attitude_rad") or {}
        self.max_abs_roll = attitude.get("max_abs_roll")
        self.max_abs_pitch = attitude.get("max_abs_pitch")
        height = cfg.get("pelvis_z_m") or {}
        self.z_min = height.get("min")
        self.z_max = height.get("max")
        gyro = cfg.get("gyro_rad_s") or {}
        self.max_abs_wx = gyro.get("max_abs_wx")
        self.max_abs_wy = gyro.get("max_abs_wy")
        self.max_abs_wz = gyro.get("max_abs_wz")
        self.require_both_feet = bool(
            cfg.get("require_both_feet_contact", True)
        )
        self.history_s = float(cfg.get("history_s", 10.0))
        # (wall_monotonic_ns, dict) — échantillons d'état locomotion reçus.
        self._samples: deque = deque()
        self.last_reasons: list[str] = []

    # ------------------------------------------------------------------
    # Alimentation (callback ROS)
    # ------------------------------------------------------------------
    def feed(self, state: dict | None, wall_ns: int | None = None) -> None:
        """Enregistre un échantillon d'état locomotion.

        `state` est le dictionnaire JSON publié par le pont M3 ; `wall_ns`
        est un temps mural monotone (time.monotonic_ns()).
        """
        if not self.enabled or not state:
            return
        if wall_ns is None:
            wall_ns = time.monotonic_ns()
        self._samples.append((wall_ns, dict(state)))
        cutoff = wall_ns - int(self.history_s * 1e9)
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    # ------------------------------------------------------------------
    # Évaluation
    # ------------------------------------------------------------------
    def latest_field(self, key: str):
        """Dernière valeur reçue pour `key` (None si jamais reçue)."""
        for _, state in reversed(self._samples):
            if key in state:
                return state[key]
        return None

    def _check_sample(self, state: dict) -> list[str]:
        reasons: list[str] = []
        if self.require_stand:
            stand = state.get("stand_command")
            forced = bool(state.get("stand_forced", False))
            if stand is None:
                reasons.append("missing field: stand_command")
            elif float(stand) != 0.0 and not forced:
                reasons.append(
                    f"not STAND (stand_command={stand}, confirmed by controller)"
                )
        for field, limit in (
            ("roll", self.max_abs_roll),
            ("pitch", self.max_abs_pitch),
            ("wx", self.max_abs_wx),
            ("wy", self.max_abs_wy),
            ("wz", self.max_abs_wz),
        ):
            value = state.get(field)
            if value is None:
                reasons.append(f"missing field: {field}")
                continue
            if limit is None:
                reasons.append(f"threshold uncharacterized: {field}")
                continue
            if abs(float(value)) > float(limit):
                reasons.append(
                    f"{field}={float(value):.4f} exceeds |limit|={limit}"
                )
        z = state.get("body_z")
        if z is None:
            reasons.append("missing field: body_z")
        else:
            if self.z_min is None or self.z_max is None:
                reasons.append("threshold uncharacterized: body_z")
            elif not (float(self.z_min) <= float(z) <= float(self.z_max)):
                reasons.append(
                    f"body_z={float(z):.3f} outside [{self.z_min}, {self.z_max}]"
                )
        if self.require_both_feet:
            for side in ("L", "R"):
                ncon = state.get(f"ncon_{side}")
                fz = state.get(f"fz_{side}")
                if ncon is None or fz is None:
                    reasons.append(f"missing field: ncon_{side}/fz_{side}")
                    continue
                # Existence d'appui : contact présent ET force normale
                # strictement positive (mj_contactForce). Aucun seuil
                # numérique de force inventé.
                if int(ncon) < 1 or float(fz) <= 0.0:
                    reasons.append(f"foot {side} not in confirmed contact")
        return reasons

    def evaluate_recent(self, window_s: float) -> tuple[bool, list[str]]:
        """Vérifie que tous les échantillons de la dernière fenêtre murale
        `window_s` satisfont les critères, avec un échantillon frais à
        l'instant de la décision.

        Retourne (ok, raisons) — raisons cumulées, échantillon par échantillon.
        """
        if not self.enabled:
            return True, []
        now = time.monotonic_ns()
        window_ns = int(window_s * 1e9)
        recent = [s for s in self._samples if s[0] > now - window_ns]
        reasons: list[str] = []
        if not recent:
            if not self._samples:
                reasons.append("no loco_state received (bridge M3 absent ?)")
            else:
                reasons.append(
                    "loco_state does not cover the full stability window"
                )
        else:
            # Échantillons suffisamment couvrants sur la fenêtre ? Au moins
            # un échantillon dans chaque moitié de la fenêtre : évite de
            # valider une fenêtre sans mesures au début (robot en mouvement
            # puis loco_state frais seulement à la fin).
            half = now - window_ns // 2
            if not any(s[0] <= half for s in recent):
                reasons.append(
                    "loco_state does not cover the full stability window"
                )
        for _, state in recent:
            reasons.extend(self._check_sample(state))
        # Fraîcheur à l'instant de la décision : le DERNIER état reçu
        # (indépendamment de la fenêtre) doit être frais.
        if self._samples:
            age_s = (now - self._samples[-1][0]) / 1e9
            if age_s > self.max_loco_age_s:
                reasons.append(
                    f"loco_state stale: age {age_s:.2f}s > {self.max_loco_age_s}s"
                )
        # Déduplication en conservant l'ordre
        seen: set[str] = set()
        self.last_reasons = [
            r for r in reasons if not (r in seen or seen.add(r))
        ]
        return (not self.last_reasons), self.last_reasons
