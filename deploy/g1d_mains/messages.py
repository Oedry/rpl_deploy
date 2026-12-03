"""Messages internes. `CommandeBasse` a les mêmes champs que `unitree_hg LowCmd_`, sans dépendre du SDK."""

from __future__ import annotations

from dataclasses import dataclass, field

from g1d_mains.slots import N_EMPLACEMENTS


@dataclass
class CommandeMoteur:
    """Mêmes champs que `unitree_hg MotorCmd_`."""

    mode: int = 0
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    kp: float = 0.0
    kd: float = 0.0


@dataclass
class CommandeBasse:
    """Mêmes champs que `unitree_hg LowCmd_` (35 moteurs)."""

    mode_pr: int = 0
    mode_machine: int = 0
    motor_cmd: list[CommandeMoteur] = field(
        default_factory=lambda: [CommandeMoteur() for _ in range(N_EMPLACEMENTS)]
    )
    crc: int = 0


@dataclass(frozen=True)
class EtatBas:
    """Copie de `rt/lowstate` utile au pont ; `t` = instant de réception (horloge monotone)."""

    mode_machine: int
    q: tuple[float, ...]
    dq: tuple[float, ...]
    temperature: tuple[float, ...]  # max des deux capteurs du moteur, °C
    motorstate: tuple[int, ...]  # champ d'erreur brut (non documenté publiquement)
    t: float


def copier_commande(source: object) -> CommandeBasse:
    """Copie n'importe quel objet aux champs de LowCmd_ (SDK ou interne) dans une `CommandeBasse`."""
    cmd = CommandeBasse(
        mode_pr=int(source.mode_pr), mode_machine=int(source.mode_machine), crc=int(source.crc)
    )
    for i in range(N_EMPLACEMENTS):
        m = source.motor_cmd[i]
        cmd.motor_cmd[i] = CommandeMoteur(
            int(m.mode), float(m.q), float(m.dq), float(m.tau), float(m.kp), float(m.kd)
        )
    return cmd
