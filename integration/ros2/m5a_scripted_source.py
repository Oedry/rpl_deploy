#!/usr/bin/env python3
"""m5a_scripted_source.py — source autonome scriptée pour la caractérisation
locomotion M5a.

Implémente le même protocole que m4_cmd_bridge.M4CmdBridge vu du contrôleur
(get_mode / set_mode / snapshot / debug_state / stand_settle_s / close /
quit_requested) mais injecte un programme de segments en TEMPS SIMULÉ,
sans ROS ni temps mural :

  segments = [
    {"t": 3.0,  "dur": 5.0, "vx": 0.15, "wz": 0.0, "kind": "walk"},
    {"t": 8.0,  "dur": 4.0, "vx": 0.0,  "wz": 0.0, "kind": "walk"},   # arrêt cmd=0 (latch)
    {"t": 12.0, "dur": 4.0, "kind": "watchdog"},                       # expiration -> stance forcée
    ...
  ]

- kind="walk"     : consigne (vx, wz) fournie en continu (mailbox vivante).
- kind="watchdog" : aucune commande (watchdog_expired=True) -> le contrôleur
                    applique son chemin d'arrêt autonome puis STANCE forcée.
- kind="stand"    : consigne nulle AVEC stand explicite demandé (walk = False).

Le temps source est le temps de contrôle (ticks 50 Hz × control_dt), cohérent
avec l'horloge des CSV du harnais (temps sim).
"""
from __future__ import annotations


class ScriptedSource:
    """Source autonome déterministe pilotée par un programme de segments."""

    def __init__(self, segments: list[dict], control_dt: float = 0.02):
        self._segments = sorted(segments, key=lambda s: float(s.get("t", 0.0)))
        self._dt = float(control_dt)
        self._ticks = 0
        self._mode = "autonomous"
        self.stand_settle_s = 1.0   # lu par LocomotionController.set_autonomous_source
        self.quit_requested = False
        self._current: dict = {}
        self._last_cmd = {"vx": 0.0, "wz": 0.0}
        self.counters = {"received": 0, "accepted": 0, "rejected_lateral": 0,
                         "watchdog_segments": 0, "mode_changes": 0}

    # -- protocole LocomotionController -------------------------------------
    def get_mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self.counters["mode_changes"] += 1
        self._mode = mode

    def snapshot(self) -> dict:
        t = self._ticks * self._dt
        seg = None
        for s in self._segments:
            if float(s.get("t", 0.0)) <= t < float(s.get("t", 0.0)) + float(s.get("dur", 0.0)):
                seg = s
                break
        self._current = dict(seg) if seg else {}
        self._ticks += 1
        if seg is None or seg.get("kind") == "watchdog":
            if seg is not None and seg.get("kind") == "watchdog":
                self.counters["watchdog_segments"] += 1
            age = self._ticks * self._dt
            return {"watchdog_expired": True, "last_cmd_age_s": age,
                    "vx": 0.0, "wz": 0.0, "stand": False}
        self.counters["received"] += 1
        self.counters["accepted"] += 1
        self._last_cmd = {"vx": float(seg.get("vx", 0.0)), "wz": float(seg.get("wz", 0.0))}
        return {"watchdog_expired": False, "last_cmd_age_s": 0.0,
                "vx": self._last_cmd["vx"], "wz": self._last_cmd["wz"],
                "stand": seg.get("kind") != "stand"}

    def debug_state(self) -> dict:
        return {"mode": self._mode, "watchdog": "expired" if (self._current or {}).get("kind") == "watchdog" else "ok",
                "last_cmd": dict(self._last_cmd), "counters": dict(self.counters),
                "source": "m5a_scripted"}

    def close(self) -> None:
        pass
