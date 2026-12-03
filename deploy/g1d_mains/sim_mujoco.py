"""Émulateur MuJoCo du G1-D vu par `rt/lowcmd` / `rt/lowstate`.

Le simulateur reçoit le MÊME message que le robot (35 emplacements : mode, q, dq, tau, kp, kd) et
applique la loi des moteurs Unitree, couple = kp (q - q_mes) + kd (dq - dq_mes) + tau, bornée par
l'effort de l'URDF.
Pas de compensation de gravité : comme sur le robot, les bras fléchissent un peu sous leur poids.

Ce que le simulateur imite aussi du robot :
- sans `rt/lowcmd` pendant `sim.coupure_commande_s`, les moteurs pilotés sont relâchés (le bras décroche) ;
- un message au CRC faux est ignoré ;
- la colonne, le tangage de taille et les roues ne sont pas dans `rt/lowcmd` : le simulateur les tient seul ;
- la pince est un moteur (0 rad fermée, 5,4 rad course complète) qui entraîne les deux mâchoires de l'URDF
  (0 à 0,041 m) : conversion des outils de simulation d'Unitree (`unitree_sim_isaaclab`) ;
- inertie de rotor et frottement sec des bras et poignets identifiés par Unitree sur un G1-D réel
  (`unitree_sim_isaaclab/robots/sysid/g1d.py`).
Ce qui n'est PAS imité : retards de commande, températures (constantes), erreurs moteur, limites de courant.
"""

from __future__ import annotations

import re
import struct
import threading
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from g1d_mains.config import Config, pose_depart_sim
from g1d_mains.mapping import machoire_depuis_q_pince, q_pince_depuis_machoire
from g1d_mains.messages import CommandeBasse, EtatBas, copier_commande
from g1d_mains.slots import N_EMPLACEMENTS, PINCES, TABLE, Role

# (armature kg·m², frottement sec N·m) identifiés par Unitree sur un G1-D réel
# (unitree_sim_isaaclab, robots/sysid/g1d.py, 2026-11-23).
SYSID_G1D: dict[str, tuple[float, float]] = {
    "left_shoulder_pitch_joint": (0.0356, 0.7672),
    "right_shoulder_pitch_joint": (0.0338, 0.8789),
    "left_shoulder_roll_joint": (0.0011, 0.4499),
    "right_shoulder_roll_joint": (0.0106, 0.5381),
    "left_shoulder_yaw_joint": (0.0053, 0.2981),
    "right_shoulder_yaw_joint": (0.0086, 0.3164),
    "left_elbow_joint": (0.0048, 0.6101),
    "right_elbow_joint": (0.0026, 0.6077),
    "left_wrist_roll_joint": (0.0121, 0.2477),
    "right_wrist_roll_joint": (0.0134, 0.2451),
    "left_wrist_pitch_joint": (0.0055, 0.3811),
    "right_wrist_pitch_joint": (0.0052, 0.3219),
    "left_wrist_yaw_joint": (0.0036, 0.2045),
    "right_wrist_yaw_joint": (0.0052, 0.2198),
}
# Articulations tenues par le robot lui-même (hors rt/lowcmd) : (kp, kd) d'un maintien raide.
TENUES_PAR_LE_ROBOT = {
    "LZ_mt_Joint": (2.0e4, 2.0e3),
    "LZ_it_Joint": (2.0e4, 2.0e3),
    "Yaw_Joint": (2000.0, 80.0),
}
FREIN_ROUES = ("Left_Wheel_Joint", "Right_Wheel_Joint")
TEMPERATURE_SIM_C = 30.0


def crc_interne(cmd: Any) -> int:
    """CRC32 des champs du message (transport en mémoire). Le transport DDS utilise celui du SDK."""
    donnees = bytearray(struct.pack("<BB", int(cmd.mode_pr), int(cmd.mode_machine)))
    for m in cmd.motor_cmd:
        donnees += struct.pack("<B5f", int(m.mode), m.q, m.dq, m.tau, m.kp, m.kd)
    return zlib.crc32(bytes(donnees))


def ajouter_cameras(texte: str, montages: dict[str, dict[str, Any]]) -> str:
    """Ajoute au MJCF une `<camera>` par montage, comme premier enfant du corps indiqué (`corps`).

    `pos` dans le repère du corps ; `xyaxes` = axes x (droite de l'image) et y (haut de l'image) de la
    caméra, qui regarde selon -z. Lève une erreur si un corps est absent.
    """
    for nom, m in montages.items():
        motif = re.compile(rf'<body name="{re.escape(str(m["corps"]))}"[^>]*>')
        trouve = motif.search(texte)
        if trouve is None:
            raise RuntimeError(f"caméra {nom} : corps {m['corps']!r} absent du MJCF")
        pos = " ".join(f"{float(v):g}" for v in m["pos"])
        axes = " ".join(f"{float(v):g}" for v in m["xyaxes"])
        balise = f'<camera name="{nom}" pos="{pos}" xyaxes="{axes}" fovy="{float(m["fovy"]):g}" />'
        texte = texte[: trouve.end()] + balise + texte[trouve.end() :]
    return texte


def charger_modele(mj: Any, cfg: Config) -> Any:
    """Charge le MJCF de la scène et ses caméras ; avec `sim.base_fixe`, sans liaison libre du châssis."""
    chemin = cfg.chemin_relatif(cfg["sim"]["scene"])
    texte = chemin.read_text(encoding="utf-8")
    texte = re.sub(
        r'meshdir="([^"]*)"', lambda m: f'meshdir="{(chemin.parent / m.group(1)).as_posix()}"', texte
    )
    if cfg["sim"]["base_fixe"]:
        texte, n = re.subn(r"<freejoint[^>]*/>", "", texte)
        if n != 1:
            raise RuntimeError(f"{chemin.name} : {n} liaison(s) libre(s) trouvée(s), 1 attendue")
    texte = ajouter_cameras(texte, cfg["cameras"]["sim"]["montages"])
    return mj.MjModel.from_xml_string(texte)


class EmulateurG1D:
    """Robot simulé : reçoit des `CommandeBasse`, produit des `EtatBas`."""

    def __init__(self, cfg: Config) -> None:
        """Charge le modèle, relie les emplacements aux articulations, pose le robot au repos."""
        import mujoco as mj  # noqa: PLC0415 - import tardif : MuJoCo n'est requis qu'en simulation

        self.mj = mj
        self.cfg = cfg
        self.m = charger_modele(mj, cfg)
        self.d = mj.MjData(self.m)
        self.mode_machine = int(cfg["sim"]["mode_machine"])
        self.coupure_s = float(cfg["sim"]["coupure_commande_s"])
        self.k_pince = q_pince_depuis_machoire(1.0)  # rad moteur par mètre de mâchoire
        self._verrou = threading.Lock()
        self._cmd: CommandeBasse | None = None
        self._t_cmd = -1e9
        self.n_crc_faux = 0
        self.n_mode_machine_faux = 0
        self.n_coupures = 0
        self._coupe = True
        self._abonnes: list[Callable[[EtatBas], None]] = []
        self._taches: list[tuple[float, Callable[[], None]]] = []  # (période en s simulées, fonction)
        self._kd_pose: dict[int, float] = {}
        self.moteurs: dict[int, tuple[int, int, int]] = {}  # emplacement -> (qadr, dofadr, actionneur)
        for i, e in TABLE.items():
            if i not in PINCES.values():
                self.moteurs[i] = self._lier(e.articulation)
        self.machoires = {
            i: [self._lier(f"{c}_dex1_finger_joint_{k}") for k in (1, 2)] for c, i in PINCES.items()
        }
        self.tenues = {nom: self._lier(nom) for nom in TENUES_PAR_LE_ROBOT}
        self.roues = [self._lier(nom) for nom in FREIN_ROUES]
        for nom, (armature, frottement) in SYSID_G1D.items():
            _, v, _ = self._lier(nom)
            self.m.dof_armature[v] = max(float(self.m.dof_armature[v]), armature)
            self.m.dof_frictionloss[v] = frottement
        for _, _, a in [*self.moteurs.values(), *self.tenues.values(), *self.roues] + [
            x for paire in self.machoires.values() for x in paire
        ]:
            self.m.actuator_ctrllimited[a] = 0
            self.m.actuator_biastype[a] = int(mj.mjtBias.mjBIAS_AFFINE)
            self.m.actuator_biasprm[a, :] = 0.0
        for _, _, a in self.roues:
            self.m.actuator_biasprm[a, 2] = -5.0  # frein visqueux
        for nom, (_, kd) in TENUES_PAR_LE_ROBOT.items():
            self.m.actuator_biasprm[self.tenues[nom][2], 2] = -kd
        self._poser_depart()
        self.verifier_role()

    def _lier(self, articulation: str) -> tuple[int, int, int]:
        mj, m = self.mj, self.m
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, articulation)
        if j < 0:
            raise RuntimeError(f"articulation absente du MJCF : {articulation}")
        actionneurs = [a for a in range(m.nu) if int(m.actuator_trnid[a, 0]) == j]
        if len(actionneurs) != 1:
            raise RuntimeError(f"{articulation} : {len(actionneurs)} actionneur(s), 1 attendu")
        return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), actionneurs[0]

    def _poser_depart(self) -> None:
        d = self.d
        for i, q in pose_depart_sim(self.cfg).items():
            d.qpos[self.moteurs[i][0]] = q
        course = machoire_depuis_q_pince(float(self.cfg["sim"]["depart_pince_rad"]))
        for paire in self.machoires.values():
            for qa, _, _ in paire:
                d.qpos[qa] = course
        h = float(self.cfg["sim"]["hauteur_colonne_m"]) / 2.0
        self._consigne_tenue = {"LZ_mt_Joint": h, "LZ_it_Joint": h, "Yaw_Joint": 0.0}
        for nom, q in self._consigne_tenue.items():
            d.qpos[self.tenues[nom][0]] = q
        self.mj.mj_forward(self.m, d)

    # ------------------------------------------------------------------------------------------- rt/lowcmd

    def recevoir(self, cmd: CommandeBasse) -> None:
        """Message `rt/lowcmd` entrant : ignoré si le CRC est faux ou si mode_machine ne correspond pas."""
        if cmd.crc != crc_interne(cmd):
            self.n_crc_faux += 1
            if self.n_crc_faux == 1:
                print("[SIM] rt/lowcmd au CRC faux : ignoré", flush=True)
            return
        if cmd.mode_machine != self.mode_machine:
            self.n_mode_machine_faux += 1
            if self.n_mode_machine_faux == 1:
                print(
                    f"[SIM] mode_machine {cmd.mode_machine} != {self.mode_machine} : rt/lowcmd ignoré",
                    flush=True,
                )
            return
        with self._verrou:
            self._cmd = cmd
            self._t_cmd = float(self.d.time)

    def ajouter_tache(self, periode_s: float, fonction: Callable[[], None]) -> None:
        """Appelle `fonction` toutes les `periode_s` secondes simulées, dans le fil de la simulation."""
        self._taches.append((periode_s, fonction))

    def abonner(self, rappel: Callable[[EtatBas], None]) -> None:
        """`rappel` reçoit chaque `rt/lowstate` simulé (500 Hz de temps simulé)."""
        self._abonnes.append(rappel)

    # ------------------------------------------------------------------------------------------- physique

    def _amortissement(self, a: int, kd: float) -> None:
        if self._kd_pose.get(a) != kd:
            self._kd_pose[a] = kd
            self.m.actuator_biasprm[a, 2] = -kd  # amortissement implicite (intégrateur implicitfast)

    def _appliquer(self) -> None:
        d = self.d
        with self._verrou:
            cmd = self._cmd
            coupe = cmd is None or (float(d.time) - self._t_cmd) > self.coupure_s
        if coupe != self._coupe:
            self._coupe = coupe
            if coupe and cmd is not None:
                self.n_coupures += 1
            print(
                f"[SIM] moteurs {'RELÂCHÉS (pas de rt/lowcmd)' if coupe else 'pilotés par rt/lowcmd'}",
                flush=True,
            )
        for i, (qa, _va, a) in self.moteurs.items():
            c = None if coupe else cmd.motor_cmd[i]
            if c is None or c.mode != 1:
                self._amortissement(a, 0.0)
                d.ctrl[a] = 0.0
                continue
            self._amortissement(a, c.kd)
            d.ctrl[a] = c.kp * (c.q - d.qpos[qa]) + c.kd * c.dq + c.tau
        for i, paire in self.machoires.items():
            c = None if coupe else cmd.motor_cmd[i]
            k = self.k_pince
            for _qa, _va, a in paire:
                if c is None or c.mode != 1:
                    self._amortissement(a, 0.0)
                    d.ctrl[a] = 0.0
                    continue
                q_moteur = k * 0.5 * sum(float(d.qpos[x[0]]) for x in paire)
                self._amortissement(a, c.kd * k * k / 2.0)
                d.ctrl[a] = 0.5 * k * (c.kp * (c.q - q_moteur) + c.kd * c.dq + c.tau)
        for nom, (qa, va, a) in self.tenues.items():
            kp, _ = TENUES_PAR_LE_ROBOT[nom]
            d.ctrl[a] = kp * (self._consigne_tenue[nom] - d.qpos[qa]) + d.qfrc_bias[va]
        for _, _, a in self.roues:
            d.ctrl[a] = 0.0

    def pas(self) -> None:
        """Un pas de physique."""
        self.mj.mj_step1(self.m, self.d)
        self._appliquer()
        self.mj.mj_step2(self.m, self.d)

    def etat(self) -> EtatBas:
        """`rt/lowstate` simulé : emplacements absents à 0, comme les outils de simulation d'Unitree."""
        d = self.d
        q = [0.0] * N_EMPLACEMENTS
        dq = [0.0] * N_EMPLACEMENTS
        for i, (qa, va, _) in self.moteurs.items():
            q[i], dq[i] = float(d.qpos[qa]), float(d.qvel[va])
        for i, paire in self.machoires.items():
            q[i] = self.k_pince * 0.5 * sum(float(d.qpos[x[0]]) for x in paire)
            dq[i] = self.k_pince * 0.5 * sum(float(d.qvel[x[1]]) for x in paire)
        return EtatBas(
            mode_machine=self.mode_machine,
            q=tuple(q),
            dq=tuple(dq),
            temperature=tuple([TEMPERATURE_SIM_C] * N_EMPLACEMENTS),
            motorstate=tuple([0] * N_EMPLACEMENTS),
            t=time.monotonic(),
        )

    def executer(self, arret: threading.Event, viewer: Any = None, temps_reel: bool = True) -> None:
        """Boucle : physique, `rt/lowstate` à 500 Hz, affichage à 60 Hz. S'arrête sur `arret`."""
        dt = float(self.m.opt.timestep)
        pas_etat = max(1, round(0.002 / dt))
        pas_vue = max(1, round((1.0 / 60.0) / dt))
        pas_taches = [(max(1, round(periode / dt)), f) for periode, f in self._taches]
        erreurs_taches = 0
        t0, n = time.monotonic(), 0
        while not arret.is_set():
            if viewer is not None and not viewer.is_running():
                arret.set()
                break
            if viewer is not None:
                with viewer.lock():
                    self.pas()
            else:
                self.pas()
            n += 1
            if not np.isfinite(self.d.qpos).all():
                arret.set()
                raise RuntimeError("[SIM] état non fini : simulation arrêtée")
            if n % pas_etat == 0:
                etat = self.etat()
                for rappel in self._abonnes:
                    rappel(etat)
            for pas_tache, tache in pas_taches:
                if n % pas_tache == 0:
                    try:
                        tache()
                    except Exception as e:  # noqa: BLE001 - une tâche annexe (caméras) n'arrête pas la physique
                        erreurs_taches += 1
                        if erreurs_taches == 1 or erreurs_taches % 100 == 0:
                            print(f"[SIM] erreur de tâche n°{erreurs_taches} : {e!r}", flush=True)
            if viewer is not None and n % pas_vue == 0:
                viewer.sync()
            if temps_reel:
                avance = n * dt - (time.monotonic() - t0)
                if avance > 0.0:
                    time.sleep(avance)

    def verifier_role(self) -> None:
        """Contrôle interne : chaque emplacement piloté a une articulation simulée."""
        for i, e in TABLE.items():
            if e.role is not Role.LIBRE and i not in self.moteurs and i not in self.machoires:
                raise RuntimeError(f"emplacement {i} sans articulation simulée")


class TransportMuJoCo:
    """Transport en mémoire : le pont parle au simulateur sans DDS (fonctionne aussi sous Windows)."""

    def __init__(self, emulateur: EmulateurG1D) -> None:
        """Relie le pont à l'émulateur."""
        self.emulateur = emulateur
        self.nom = "MuJoCo en mémoire"

    def demarrer(self, sur_etat: Callable[[EtatBas], None]) -> None:
        """Abonne le pont au `rt/lowstate` simulé."""
        self.emulateur.abonner(sur_etat)

    def nouvelle_commande(self) -> CommandeBasse:
        """Message vierge."""
        return CommandeBasse()

    def signer(self, cmd: CommandeBasse) -> None:
        """Pose le CRC interne."""
        cmd.crc = crc_interne(cmd)

    def publier(self, cmd: CommandeBasse) -> None:
        """Remet une copie du message au simulateur (le pont continue de modifier le sien)."""
        self.emulateur.recevoir(copier_commande(cmd))

    def fermer(self) -> None:
        """Rien à fermer."""


def chemin_scene(cfg: Config) -> Path:
    """Chemin absolu du MJCF utilisé."""
    return cfg.chemin_relatif(cfg["sim"]["scene"])


class RenduCameras:
    """Vues des caméras simulées (rendu MuJoCo hors écran), créées et lues dans le fil de la simulation."""

    def __init__(self, emulateur: EmulateurG1D, noms: list[str], hauteur: int, largeur: int) -> None:
        """Crée le moteur de rendu (contexte OpenGL du fil courant)."""
        mj = emulateur.mj
        for nom in noms:
            if mj.mj_name2id(emulateur.m, mj.mjtObj.mjOBJ_CAMERA, nom) < 0:
                raise RuntimeError(f"caméra {nom} absente du modèle")
        self.emulateur = emulateur
        self.noms = noms
        self._rendu = mj.Renderer(emulateur.m, hauteur, largeur)

    def images(self) -> dict[str, np.ndarray]:
        """Une image BGR par caméra."""
        sortie = {}
        for nom in self.noms:
            self._rendu.update_scene(self.emulateur.d, camera=nom)
            sortie[nom] = np.ascontiguousarray(self._rendu.render()[:, :, ::-1])
        return sortie

    def fermer(self) -> None:
        """Libère le contexte de rendu."""
        self._rendu.close()


class TacheCameras:
    """Publie les vues simulées sur le service d'images de test (`serveur_cameras`), à la cadence du YAML.

    Le moteur de rendu est créé au premier appel, donc dans le fil de la simulation. En cas d'échec (pas
    d'OpenGL, par exemple), l'erreur est écrite une fois et les caméras sont coupées : la physique continue.
    """

    def __init__(self, emulateur: EmulateurG1D, cfg: Config) -> None:
        """Ouvre le service d'images (127.0.0.1) et inscrit la tâche dans l'émulateur."""
        from g1d_mains import serveur_cameras  # noqa: PLC0415 - pyzmq seulement si les caméras sont demandées

        s = cfg["cameras"]["sim"]
        self.emulateur = emulateur
        self.noms = list(cfg["cameras"]["flux"])
        self.hauteur, self.largeur = int(s["hauteur"]), int(s["largeur"])
        self.serveur = serveur_cameras.depuis_config(cfg)
        self._rendu: RenduCameras | None = None
        self.actif = True
        emulateur.ajouter_tache(1.0 / float(s["fps"]), self)

    def __call__(self) -> None:
        """Rend et publie une image par caméra."""
        if not self.actif:
            return
        try:
            if self._rendu is None:
                self._rendu = RenduCameras(self.emulateur, self.noms, self.hauteur, self.largeur)
                print(f"[SIM] caméras simulées publiées : {', '.join(self.noms)}", flush=True)
            for nom, image in self._rendu.images().items():
                self.serveur.publier(nom, image)
        except Exception as e:  # noqa: BLE001 - les caméras sont annexes : on les coupe, la physique continue
            self.actif = False
            print(
                f"[SIM] caméras simulées coupées : {e!r} (sous Linux sans écran : export MUJOCO_GL=egl)",
                flush=True,
            )

    def fermer(self) -> None:
        """Libère le rendu et le service d'images."""
        if self._rendu is not None:
            self._rendu.fermer()
        self.serveur.fermer()
