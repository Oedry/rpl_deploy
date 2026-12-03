"""
teleop_core.py — logique de sécurité et d'arbitrage de la téléopération G1.

Aucune dépendance ROS / HTTP : tout ce qui décide "quelle vitesse part vers le
robot" est ici, pour pouvoir être testé seul (voir test_teleop_core.py).

Principes :
  * l'humain (manette / clavier) a TOUJOURS priorité sur l'agent ;
  * l'agent (Mistral Vibe) n'agit que si l'opérateur l'a armé dans l'interface ;
  * toute commande agent est bornée en vitesse ET en durée ;
  * toute commande est limitée en accélération (rampe) ;
  * l'arrêt d'urgence est verrouillé jusqu'à un reset explicite de l'humain ;
  * sans commande fraîche, la sortie retombe à zéro.

Convention des vitesses : REP-103, unités SI (vx avant m/s, vy gauche m/s,
wz lacet anti-horaire rad/s).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


@dataclass
class Limits:
    # Plafonds humain (m/s, m/s, rad/s) avant application du curseur de vitesse
    human_max: tuple = (0.6, 0.4, 1.0)
    # Plafonds agent (plus bas que l'humain)
    agent_max: tuple = (0.3, 0.2, 0.5)
    # Durée max d'une commande agent (s) : au-delà, il doit réémettre
    agent_max_duration: float = 3.0
    # Accélérations max (m/s², m/s², rad/s²)
    accel: tuple = (1.5, 1.0, 3.0)
    # Fraîcheur max d'une entrée humaine (s)
    human_timeout: float = 0.3


@dataclass
class TeleopState:
    estop: bool = False
    agent_armed: bool = False
    speed_scale: float = 0.5          # curseur de vitesse humain, 0..1
    # entrée humaine
    human_cmd: tuple = (0.0, 0.0, 0.0)   # normalisé [-1, 1]
    human_deadman: bool = False
    human_time: float = -1e9
    # commande agent
    agent_cmd: tuple = (0.0, 0.0, 0.0)   # m/s, m/s, rad/s (déjà bornée)
    agent_until: float = -1e9
    # sortie
    out: tuple = (0.0, 0.0, 0.0)
    source: str = "idle"
    reason: str = ""                  # dernier motif de refus / info
    log: list = field(default_factory=list)


class TeleopCore:
    def __init__(self, limits: Limits | None = None, clock=time.monotonic):
        self.limits = limits or Limits()
        self.clock = clock
        self.s = TeleopState()
        self._last_tick = clock()

    # -------------------------------------------------------------- humain
    def human_input(self, vx: float, vy: float, wz: float, deadman: bool) -> None:
        """Entrée normalisée [-1,1] de l'UI. deadman=False => ignorée."""
        s = self.s
        s.human_cmd = (_clamp(float(vx), 1.0), _clamp(float(vy), 1.0), _clamp(float(wz), 1.0))
        s.human_deadman = bool(deadman)
        s.human_time = self.clock()
        if deadman:
            # l'humain reprend la main : toute commande agent en cours est annulée
            s.agent_until = -1e9
            s.agent_cmd = (0.0, 0.0, 0.0)

    def set_speed_scale(self, scale: float) -> None:
        self.s.speed_scale = _clamp(float(scale), 1.0) if scale >= 0 else 0.0

    def set_estop(self, on: bool, by_human: bool = True) -> tuple[bool, str]:
        """Déclenchement : humain ou agent. Reset : humain uniquement."""
        s = self.s
        if on:
            s.estop = True
            s.agent_armed = False
            s.agent_until = -1e9
            s.agent_cmd = (0.0, 0.0, 0.0)
            s.out = (0.0, 0.0, 0.0)           # coupure instantanée, sans rampe
            s.reason = "arrêt d'urgence"
            return True, "estop"
        if not by_human:
            return False, "reset de l'arrêt d'urgence réservé à l'opérateur"
        s.estop = False
        s.agent_armed = False                  # on repart toujours agent désarmé
        s.reason = "arrêt d'urgence levé (agent désarmé)"
        return True, "reset"

    def arm_agent(self, armed: bool) -> tuple[bool, str]:
        s = self.s
        if armed and s.estop:
            return False, "arrêt d'urgence actif"
        s.agent_armed = bool(armed)
        if not armed:
            s.agent_until = -1e9
            s.agent_cmd = (0.0, 0.0, 0.0)
        return True, "armé" if armed else "désarmé"

    # --------------------------------------------------------------- agent
    def agent_command(self, vx: float, vy: float, wz: float, duration: float) -> tuple[bool, str, dict]:
        """Commande de l'agent en unités SI. Retourne (accepté, message, bornée)."""
        s, lim = self.s, self.limits
        if s.estop:
            return False, "refusé : arrêt d'urgence actif", {}
        if not s.agent_armed:
            return False, "refusé : l'opérateur n'a pas armé l'agent dans l'interface", {}
        if self._human_active():
            return False, "refusé : l'opérateur tient la manette / le clavier", {}
        capped = (
            _clamp(float(vx), lim.agent_max[0]),
            _clamp(float(vy), lim.agent_max[1]),
            _clamp(float(wz), lim.agent_max[2]),
        )
        dur = max(0.0, min(float(duration), lim.agent_max_duration))
        s.agent_cmd = capped
        s.agent_until = self.clock() + dur
        note = ""
        if capped != (float(vx), float(vy), float(wz)) or dur != float(duration):
            note = " (bornée aux plafonds de sécurité)"
        return True, f"accepté{note}", {"vx": capped[0], "vy": capped[1], "wz": capped[2], "duration": dur}

    def agent_stop(self) -> None:
        self.s.agent_cmd = (0.0, 0.0, 0.0)
        self.s.agent_until = -1e9

    # ---------------------------------------------------------------- tick
    def _human_active(self) -> bool:
        s = self.s
        fresh = (self.clock() - s.human_time) <= self.limits.human_timeout
        return fresh and s.human_deadman

    def tick(self) -> tuple[float, float, float]:
        """À appeler à ~20 Hz. Retourne la vitesse à publier (m/s, m/s, rad/s)."""
        s, lim = self.s, self.limits
        now = self.clock()
        dt = max(1e-3, min(0.2, now - self._last_tick))
        self._last_tick = now

        if s.estop:
            s.out = (0.0, 0.0, 0.0)
            s.source = "estop"
            return s.out

        if self._human_active():
            target = tuple(
                s.human_cmd[i] * lim.human_max[i] * s.speed_scale for i in range(3)
            )
            s.source = "human"
        elif s.agent_armed and now < s.agent_until:
            target = s.agent_cmd
            s.source = "agent"
        else:
            target = (0.0, 0.0, 0.0)
            s.source = "idle"
            if s.agent_armed and s.agent_until > -1e8 and now >= s.agent_until:
                s.agent_until = -1e9            # commande expirée

        out = []
        for i in range(3):
            step = lim.accel[i] * dt
            delta = _clamp(target[i] - s.out[i], step)
            out.append(s.out[i] + delta)
        s.out = tuple(out)
        return s.out

    def snapshot(self) -> dict:
        s, lim = self.s, self.limits
        now = self.clock()
        return {
            "estop": s.estop,
            "agent_armed": s.agent_armed,
            "source": s.source,
            "speed_scale": s.speed_scale,
            "cmd": {"vx": s.out[0], "vy": s.out[1], "wz": s.out[2]},
            "human_active": self._human_active(),
            "agent_remaining": max(0.0, s.agent_until - now) if s.agent_until > -1e8 else 0.0,
            "limits": {
                "human_max": list(lim.human_max),
                "agent_max": list(lim.agent_max),
                "agent_max_duration": lim.agent_max_duration,
            },
            "reason": s.reason,
        }
