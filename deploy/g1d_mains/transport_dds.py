"""Transport DDS avec le SDK officiel `unitree_sdk2py` : vrai robot (domaine 0) ou simulateur DDS (domaine 1).

Implémentation recommandée par Unitree (exemple `g1_low_level_example.py`, xr_teleoperate) :
`ChannelFactoryInitialize(domaine, interface)`, `ChannelSubscriber("rt/lowstate", LowState_)`,
`ChannelPublisher("rt/lowcmd", LowCmd_)`, message `unitree_hg_msg_dds__LowCmd_()`,
CRC posé par `CRC().Crc(msg)`.
Le CRC du SDK Python n'existe que sous Linux (x86_64, aarch64).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from g1d_mains.messages import EtatBas


class TransportDDS:
    """`rt/lowstate` -> `EtatBas`, `rt/lowcmd` <- message LowCmd_ du SDK."""

    def __init__(self, domaine: int, interface: str | None) -> None:
        """Initialise la fabrique DDS. Lève une erreur claire si le SDK est absent."""
        try:
            from unitree_sdk2py.core.channel import (  # noqa: PLC0415 - import tardif : SDK facultatif en simulation
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # noqa: PLC0415
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # noqa: PLC0415
            from unitree_sdk2py.utils.crc import CRC  # noqa: PLC0415
        except ImportError as e:
            raise RuntimeError(
                "unitree_sdk2py introuvable : installer "
                "https://github.com/unitreerobotics/unitree_sdk2_python "
                "(pip install -e .) sous Linux"
            ) from e
        self.nom = f"DDS domaine {domaine}, interface {interface or 'auto'}"
        ChannelFactoryInitialize(domaine, interface)
        self._ChannelSubscriber = ChannelSubscriber
        self._LowState = LowState_
        self._fabrique = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._sub: Any = None
        self._rappel: Callable[[EtatBas], None] | None = None
        self.n_erreurs_reception = 0

    def demarrer(self, sur_etat: Callable[[EtatBas], None]) -> None:
        """Abonne `rt/lowstate`."""
        self._rappel = sur_etat
        self._sub = self._ChannelSubscriber("rt/lowstate", self._LowState)
        self._sub.Init(self._sur_message, 10)

    def _sur_message(self, msg: Any) -> None:
        try:
            ms = msg.motor_state
            etat = EtatBas(
                mode_machine=int(msg.mode_machine),
                q=tuple(float(m.q) for m in ms),
                dq=tuple(float(m.dq) for m in ms),
                temperature=tuple(float(max(m.temperature)) for m in ms),
                motorstate=tuple(int(m.motorstate) for m in ms),
                t=time.monotonic(),
            )
        except Exception as e:  # noqa: BLE001 - un message illisible est compté et écrit, jamais avalé
            self.n_erreurs_reception += 1
            if self.n_erreurs_reception == 1 or self.n_erreurs_reception % 500 == 0:
                print(f"[DDS] rt/lowstate illisible (n°{self.n_erreurs_reception}) : {e!r}", flush=True)
            return
        if self._rappel is not None:
            self._rappel(etat)

    def nouvelle_commande(self) -> Any:
        """Message LowCmd_ unitree_hg vierge (35 moteurs)."""
        return self._fabrique()

    def signer(self, cmd: Any) -> None:
        """Pose le CRC du SDK."""
        cmd.crc = self._crc.Crc(cmd)

    def publier(self, cmd: Any) -> None:
        """Écrit sur `rt/lowcmd`."""
        self._pub.Write(cmd)

    def fermer(self) -> None:
        """Ferme les canaux."""
        for canal in (self._sub, self._pub):
            if canal is not None:
                try:
                    canal.Close()
                except Exception as e:  # noqa: BLE001
                    print(f"[DDS] fermeture : {e!r}", flush=True)


def verifier_services(delai_s: float = 3.0) -> str | None:
    """Interroge (en lecture seule) le sélecteur de modes du robot. Rend le nom du service actif, ou None.

    N'appelle JAMAIS `ReleaseMode` : on ne touche pas aux services du robot. Si le sélecteur ne répond pas
    (il peut ne pas exister sur le G1-D), on le signale et on rend None.
    """
    try:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (  # noqa: PLC0415
            MotionSwitcherClient,
        )

        client = MotionSwitcherClient()
        client.SetTimeout(delai_s)
        client.Init()
        code, resultat = client.CheckMode()
    except Exception as e:  # noqa: BLE001
        print(
            f"[DDS] sélecteur de modes injoignable ({e!r}) : vérifier avec le mentor "
            "que rien d'autre ne publie",
            flush=True,
        )
        return None
    if code != 0 or resultat is None:
        print(
            f"[DDS] sélecteur de modes : pas de réponse (code {code}) ; vérifier avec le mentor", flush=True
        )
        return None
    nom = resultat.get("name") or None
    print(f"[DDS] sélecteur de modes : service actif = {nom!r}", flush=True)
    return nom
