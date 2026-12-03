"""Lecture seule de `rt/lowstate` : vérifie qu'on reçoit le robot. NE PUBLIE RIEN, ne peut rien faire bouger.

    python -m g1d_mains.outils.lire_lowstate <interface>                 # robot : domaine 0
    python -m g1d_mains.outils.lire_lowstate lo --domaine 1              # simulateur DDS local

Affiche une fois les angles utiles au test (poignets, coudes, taille, pinces) et la cadence de réception.
Des valeurs plausibles sont attendues (pas 0 partout). Code de sortie 1 si rien n'est reçu.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from typing import Any

NOMS = {
    12: "lacet de taille",
    13: "emplacement 13",
    14: "tangage de taille",
    15: "épaule pitch G",
    16: "épaule roll G",
    17: "épaule yaw G",
    18: "coude G",
    19: "poignet roll G",
    20: "poignet pitch G",
    21: "poignet yaw G",
    22: "épaule pitch D",
    23: "épaule roll D",
    24: "épaule yaw D",
    25: "coude D",
    26: "poignet roll D",
    27: "poignet pitch D",
    28: "poignet yaw D",
    31: "pince G (0 = fermée)",
    33: "pince D (0 = fermée)",
}


def main() -> int:
    """Écoute `rt/lowstate` pendant `--duree` secondes et affiche ce qui a été reçu."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("interface", help="interface réseau reliée au robot (ip -br a), ou lo pour le simulateur")
    p.add_argument("--domaine", type=int, default=0, help="domaine DDS : 0 = robot, 1 = simulateur")
    p.add_argument("--duree", type=float, default=2.0, help="durée d'écoute (s)")
    a = p.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # noqa: PLC0415
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # noqa: PLC0415

    verrou = threading.Lock()
    recu: dict[str, Any] = {"msg": None, "n": 0}

    def sur_etat(msg: Any) -> None:
        with verrou:
            recu["msg"] = msg
            recu["n"] += 1

    ChannelFactoryInitialize(a.domaine, a.interface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(sur_etat, 10)
    print(f"Écoute de rt/lowstate sur {a.interface}, domaine {a.domaine}, {a.duree:g} s (lecture seule)…")
    time.sleep(a.duree)
    with verrou:
        msg, n = recu["msg"], recu["n"]
    if msg is None:
        print("Rien reçu : vérifiez l'interface (ip -br a), l'adresse 192.168.123.x et le domaine.")
        return 1
    print(
        f"{n} messages reçus en {a.duree:g} s, soit {n / a.duree:.0f} Hz ; mode_machine = {msg.mode_machine}"
    )
    for i, nom in NOMS.items():
        m = msg.motor_state[i]
        print(
            f"  [{i:2d}] {nom:22s} q = {m.q:+.3f} rad   T = {max(m.temperature)} °C   erreur = {m.motorstate}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
