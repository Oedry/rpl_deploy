"""Lecture et validation de `config_g1d_mains.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from g1d_mains.slots import AXES_BRAS, BRAS, POIGNETS, Q_PINCE_OUVERTE_MAX, TABLE, borner

ICI = Path(__file__).resolve().parent
CONFIG_DEFAUT = ICI / "config_g1d_mains.yaml"


@dataclass(frozen=True)
class Config:
    """Réglages validés. `brut` garde le dictionnaire YAML complet."""

    brut: dict[str, Any]
    chemin: Path

    def __getitem__(self, cle: str) -> Any:
        """Accès direct aux sections du YAML."""
        return self.brut[cle]

    def chemin_relatif(self, valeur: str) -> Path:
        """Résout un chemin du YAML par rapport au dossier du fichier de configuration."""
        p = Path(valeur)
        return p if p.is_absolute() else (self.chemin.parent / p).resolve()


def _pose_bras(section: dict[str, float]) -> dict[int, float]:
    pose: dict[int, float] = {}
    for cote in ("left", "right"):
        for axe, i in zip(AXES_BRAS, BRAS[cote], strict=True):
            q = float(section[axe])
            if cote == "right" and axe in ("shoulder_roll", "shoulder_yaw"):
                q = -q
            pose[i] = q
    return pose


def pose_posture(cfg: Config) -> dict[int, float]:
    """Consignes de la posture de travail (bras + poignets), bornées."""
    pose = _pose_bras(cfg["posture"]["bras_gauche"])
    for cote in ("left", "right"):
        for k, i in enumerate(POIGNETS[cote]):
            pose[i] = float(cfg["posture"]["poignets"][k])
    return {i: borner(i, q) for i, q in pose.items()}


def pose_depart_sim(cfg: Config) -> dict[int, float]:
    """Pose de départ du robot simulé (emplacements des bras et des pinces)."""
    pose = _pose_bras(cfg["sim"]["depart_bras_gauche"])
    for cote in ("left", "right"):
        for i in POIGNETS[cote]:
            pose[i] = 0.0
    return pose


def charger(chemin: str | Path | None = None) -> Config:
    """Charge le YAML et vérifie les valeurs qui touchent à la sécurité."""
    p = Path(chemin) if chemin else CONFIG_DEFAUT
    with p.open(encoding="utf-8") as f:
        brut = yaml.safe_load(f)
    cfg = Config(brut=brut, chemin=p.resolve())
    erreurs: list[str] = []
    freq = float(cfg["publication"]["frequence_hz"])
    if not 100.0 <= freq <= 1000.0:
        erreurs.append(f"publication.frequence_hz={freq} hors de [100, 1000]")
    q_ouv = float(cfg["pince"]["q_ouverte_rad"])
    if not 0.0 < q_ouv <= Q_PINCE_OUVERTE_MAX:
        erreurs.append(f"pince.q_ouverte_rad={q_ouv} hors de ]0, {Q_PINCE_OUVERTE_MAX}]")
    if float(cfg["pince"]["ecart_ouvert_m"]) <= float(cfg["pince"]["ecart_ferme_m"]) + 0.01:
        erreurs.append("pince.ecart_ouvert_m doit dépasser ecart_ferme_m d'au moins 1 cm")
    v = float(cfg["posture"]["vitesse_bras_rad_s"])
    if not 0.0 < v <= 0.5:
        erreurs.append(f"posture.vitesse_bras_rad_s={v} hors de ]0, 0.5]")
    for i, q in pose_posture(cfg).items():
        brut_q = _pose_bras(cfg["posture"]["bras_gauche"]).get(i)
        if brut_q is not None and abs(brut_q - q) > 1e-9:
            erreurs.append(f"posture : {TABLE[i].articulation}={brut_q} hors bornes")
    for cle in ("signe", "gain", "amplitude_rad"):
        if len(cfg["poignets"][cle]) != 3:
            erreurs.append(f"poignets.{cle} doit avoir 3 valeurs")
    if any(abs(abs(float(s)) - 1.0) > 1e-9 for s in cfg["poignets"]["signe"]):
        erreurs.append("poignets.signe : chaque valeur vaut 1 ou -1")
    if erreurs:
        raise ValueError("configuration refusée :\n  - " + "\n  - ".join(erreurs))
    return cfg
