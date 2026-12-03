"""Simulateur DDS du G1-D (méthode sim2real d'Unitree, comme `unitree_mujoco`) : domaine 1, interface `lo`.

Lance l'émulateur MuJoCo derrière de vrais topics DDS : il s'abonne à `rt/lowcmd` (LowCmd_ unitree_hg,
CRC du SDK vérifié) et publie `rt/lowstate` (LowState_). Le pont tourne alors EXACTEMENT comme sur le
robot, avec `--mode sim-dds` : seuls le domaine et l'interface changent. Linux uniquement (CRC du SDK).

    python -m g1d_mains.simulateur_dds            # terminal 1 (--cameras : vues tête et poignets simulées)
    python -m g1d_mains --mode sim-dds --envoyer  # terminal 2
"""

from __future__ import annotations

import argparse
import threading
from typing import Any

from g1d_mains.config import charger
from g1d_mains.messages import EtatBas, copier_commande
from g1d_mains.sim_mujoco import EmulateurG1D, crc_interne


def main() -> None:
    """Sert l'émulateur sur DDS jusqu'à Ctrl-C ou fermeture de la fenêtre."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--headless", action="store_true", help="sans fenêtre")
    p.add_argument(
        "--cameras", action="store_true", help="publie les vues simulées (tête, poignets) sur 127.0.0.1"
    )
    args = p.parse_args()
    cfg = charger(args.config)

    from unitree_sdk2py.core.channel import (  # noqa: PLC0415
        ChannelFactoryInitialize,
        ChannelPublisher,
        ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_  # noqa: PLC0415
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # noqa: PLC0415
    from unitree_sdk2py.utils.crc import CRC  # noqa: PLC0415

    emu = EmulateurG1D(cfg)
    cameras = None
    if args.cameras:
        from g1d_mains.sim_mujoco import TacheCameras  # noqa: PLC0415

        cameras = TacheCameras(emu, cfg)
    ChannelFactoryInitialize(int(cfg["dds"]["domaine_sim"]), str(cfg["dds"]["interface_sim"]))
    crc = CRC()
    n_faux = 0

    def sur_lowcmd(msg: Any) -> None:
        nonlocal n_faux
        if msg.crc != crc.Crc(msg):
            n_faux += 1
            if n_faux == 1 or n_faux % 500 == 0:
                print(f"[SIM-DDS] rt/lowcmd au CRC faux ignoré (n°{n_faux})", flush=True)
            return
        cmd = copier_commande(msg)
        cmd.crc = crc_interne(cmd)  # l'émulateur vérifie son propre CRC interne
        emu.recevoir(cmd)

    pub = ChannelPublisher("rt/lowstate", LowState_)
    pub.Init()
    sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
    sub.Init(sur_lowcmd, 10)
    msg_etat = unitree_hg_msg_dds__LowState_()

    def publier_etat(etat: EtatBas) -> None:
        msg_etat.mode_machine = etat.mode_machine
        for i, m in enumerate(msg_etat.motor_state):
            m.q, m.dq = etat.q[i], etat.dq[i]
            m.temperature = [int(etat.temperature[i])] * 2
        msg_etat.crc = crc.Crc(msg_etat)
        pub.Write(msg_etat)

    emu.abonner(publier_etat)
    arret = threading.Event()
    print("[SIM-DDS] prêt : rt/lowstate publié, rt/lowcmd écouté (Ctrl-C pour quitter)", flush=True)
    try:
        if args.headless:
            emu.executer(arret)
        else:
            import mujoco.viewer  # noqa: PLC0415

            with mujoco.viewer.launch_passive(emu.m, emu.d) as viewer:
                emu.executer(arret, viewer)
    except KeyboardInterrupt:
        print("[SIM-DDS] arrêt", flush=True)
    finally:
        arret.set()
        if cameras is not None:
            cameras.fermer()


if __name__ == "__main__":
    main()
