#!/usr/bin/env python3
"""m5_mission_fsm.py — machine à états de mission de scan (M5c).

FSM pur (aucune dépendance ROS), thread-safe, testable unitairement.
Le nœud orchestrateur (m5_mission_node.py) exécute les effets de bord
(ROS, sous-process de reconstruction) ; cette classe ne décide que des
transitions.

États (mission M5) :
  IDLE          prêt, aucune mission
  INITIALIZING  vérifications système (capteurs, TF, pont M4, mode auto)
  MAPPING       état de l'environnement figé avant planification
  PLANNING      goal /scan_object envoyé, route en calcul
  NAVIGATING    robot en déplacement vers un point de vue
  STOPPING      consigne d'arrêt envoyée (fin de segment)
  STABILIZING   attente de la fenêtre d'images stables (gating scanner)
  CAPTURING     acquisition RGB-D au point de vue
  INTEGRATING   reconstruction TSDF sur le bag
  QUALITY_CHECK lecture des métriques qualité
  COMPLETED     mission réussie (retour IDLE automatique)
  PAUSED        mission suspendue par l'opérateur (goal annulé)
  CANCELING     annulation en cours (goal annulé + arrêt)
  ERROR         échec mission (retour SAFE_STOP)
  SAFE_STOP     arrêt sûr : mode M4 = manual, stance forcée

Transitions illégales -> RuntimeError explicite (jamais de bascule
silencieuse). État observé via state() / to_json().
"""
from __future__ import annotations

import json
import threading
import time

IDLE = "IDLE"
INITIALIZING = "INITIALIZING"
MAPPING = "MAPPING"
PLANNING = "PLANNING"
NAVIGATING = "NAVIGATING"
STOPPING = "STOPPING"
STABILIZING = "STABILIZING"
CAPTURING = "CAPTURING"
INTEGRATING = "INTEGRATING"
QUALITY_CHECK = "QUALITY_CHECK"
COMPLETED = "COMPLETED"
PAUSED = "PAUSED"
CANCELING = "CANCELING"
ERROR = "ERROR"
SAFE_STOP = "SAFE_STOP"

ALL_STATES = (
    IDLE, INITIALIZING, MAPPING, PLANNING, NAVIGATING, STOPPING,
    STABILIZING, CAPTURING, INTEGRATING, QUALITY_CHECK, COMPLETED,
    PAUSED, CANCELING, ERROR, SAFE_STOP,
)

# Transitions autorisées. Toute transition absente -> RuntimeError.
_TRANSITIONS: dict[str, tuple[str, ...]] = {
    IDLE: (INITIALIZING, SAFE_STOP),
    INITIALIZING: (MAPPING, ERROR, SAFE_STOP, CANCELING),
    MAPPING: (PLANNING, ERROR, SAFE_STOP, CANCELING),
    PLANNING: (NAVIGATING, COMPLETED, ERROR, SAFE_STOP, CANCELING),
    # PLANNING -> COMPLETED : route vide (déjà en couverture) validée direct.
    NAVIGATING: (STOPPING, STABILIZING, PLANNING, INTEGRATING, ERROR,
                 SAFE_STOP, CANCELING),
    STOPPING: (STABILIZING, NAVIGATING, INTEGRATING, ERROR, SAFE_STOP,
               CANCELING),
    STABILIZING: (CAPTURING, INTEGRATING, NAVIGATING, ERROR, SAFE_STOP,
                  CANCELING),
    # -> INTEGRATING depuis NAVIGATING/STOPPING/STABILIZING : le résultat
    # de l'action scan peut arriver pendant ces phases quand le critère
    # de complétion (11/12 secteurs) est atteint entre deux événements de
    # feedback (course mesurée mission E2E n°12 : STABILIZING ->
    # INTEGRATING à 11/12). Le résultat d'action fait autorité.
    CAPTURING: (PLANNING, INTEGRATING, ERROR, SAFE_STOP, CANCELING),
    # CAPTURING -> PLANNING : vue suivante ; -> INTEGRATING : dernière vue.
    INTEGRATING: (QUALITY_CHECK, ERROR, SAFE_STOP, CANCELING),
    QUALITY_CHECK: (COMPLETED, ERROR, SAFE_STOP, CANCELING),
    COMPLETED: (IDLE, ERROR),
    PAUSED: (INITIALIZING, IDLE, SAFE_STOP),
    CANCELING: (PAUSED, IDLE, SAFE_STOP, ERROR),
    ERROR: (SAFE_STOP, IDLE),
    SAFE_STOP: (IDLE, PAUSED, ERROR),
}


class MissionFsm:
    """Machine à états de mission, thread-safe, transitions explicites."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = IDLE
        self._history: list[dict] = [{
            "state": IDLE, "wall_s": time.time(), "reason": "init"}]
        self._detail: str = ""
        self._mission_id: str | None = None

    # ------------------------------------------------------------- lecture
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def state_in(self, *states: str) -> bool:
        with self._lock:
            return self._state in states

    def detail(self) -> str:
        with self._lock:
            return self._detail

    def history(self) -> list[dict]:
        with self._lock:
            return list(self._history)

    def to_json(self) -> str:
        with self._lock:
            return json.dumps({
                "state": self._state,
                "mission_id": self._mission_id,
                "detail": self._detail,
                "history_len": len(self._history),
                "last_change_wall_s": self._history[-1]["wall_s"],
            })

    def to_dict(self) -> dict:
        return json.loads(self.to_json())

    # ---------------------------------------------------------- transitions
    def transition(self, new_state: str, reason: str = "",
                   detail: str = "", mission_id: str | None = None) -> str:
        """Change d'état. Retourne l'ancien état. RuntimeError si illégal."""
        with self._lock:
            old = self._state
            if new_state not in ALL_STATES:
                raise RuntimeError(f"unknown mission state: {new_state!r}")
            if new_state == ERROR and not detail.strip():
                detail = reason.strip() or "mission entered ERROR"
            if new_state == old:
                self._detail = detail or self._detail
                return old
            if new_state not in _TRANSITIONS[old]:
                raise RuntimeError(
                    f"illegal mission transition {old} -> {new_state}"
                    + (f" ({reason})" if reason else ""))
            self._state = new_state
            if mission_id is not None:
                self._mission_id = mission_id
            self._detail = detail
            self._history.append({
                "from": old, "to": new_state, "reason": reason,
                "detail": detail, "wall_s": time.time(),
            })
            # historique borné (pas de croissance infinie en erreur répétée)
            if len(self._history) > 500:
                del self._history[:200]
            return old

    def force_state(self, new_state: str, reason: str) -> str:
        """Sortie de secours : transition forcée, TRACEE comme telle.

        Réservé au chemin d'erreur (ex. ERROR -> SAFE_STOP après un
        enchaînement illégal). Ne jamais utiliser dans le chemin nominal.
        """
        with self._lock:
            old = self._state
            self._state = new_state
            if new_state == ERROR:
                self._detail = reason.strip() or "forced transition to ERROR"
            self._history.append({
                "from": old, "to": new_state, "reason": reason,
                "detail": self._detail if new_state == ERROR else "",
                "forced": True, "wall_s": time.time(),
            })
            return old
