"""Lanceur du test poignets + pinces Dex1 du G1-D au Leap Motion.

Trois modes, un seul code de commande (le pont) :
  sim      MuJoCo dans le même processus (sans DDS, fonctionne aussi sous Windows)
  sim-dds  simulateur DDS local (`python -m g1d_mains.simulateur_dds`), domaine 1, interface lo
  reel     G1-D, domaine 0, interface reliée au robot ; DRY-RUN tant que --envoyer n'est pas donné

Exemples (depuis le dossier `deploy/`) :
  python -m g1d_mains --mode sim --source synthetique --headless --duree 30 --verifier
  python -m g1d_mains --mode sim --source leap
  python -m g1d_mains --mode reel --interface enp3s0                 # dry-run : lit, calcule, affiche
  python -m g1d_mains --mode reel --interface enp3s0 --envoyer       # publie, après deux confirmations
  # premier mouvement : un seul poignet, un seul axe, petite amplitude
  python -m g1d_mains --mode reel --interface eth0 --envoyer \
      --cotes left --organes roll --echelle-amplitude 0.3

Commandes en cours d'essai (taper puis Entrée ; touches N/O/F/Q dans la fenêtre MuJoCo) :
  n  recentrer les poignets (milieu de course) sur la main actuelle
  o  calibrer la pince « main ouverte » (après 3 s)      f  calibrer « main fermée »
  q  quitter : retour lent à la pose de départ, puis arrêt de la publication

Caméras (--cameras) : une fenêtre séparée affiche la tête et les deux poignets (lecture seule, autre
processus : elle ne peut ni ralentir la publication ni faire bouger le robot).
Robot : service d'images du PC2 ; sim : vues MuJoCo ; sim-dds : lancer le simulateur avec --cameras.
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from g1d_mains.config import Config, charger, pose_posture
from g1d_mains.pont import PontMains
from g1d_mains.slots import BRAS, PINCES, POIGNETS, POSTURE, TABLE, TELEOP
from g1d_mains.teleop import Restriction, TeleopMains


def _lire_clavier(commandes: queue.SimpleQueue) -> None:
    for ligne in sys.stdin:
        commandes.put(ligne.strip().lower()[:1])


def _confirmer(message: str) -> None:
    input(f"\n>>> {message}\n>>> Entrée pour continuer, Ctrl-C pour abandonner : ")


def _afficher_pose(titre: str, pose: dict[int, float]) -> None:
    print(f"[G1D] {titre}", flush=True)
    for cote in ("left", "right"):
        bras = " ".join(f"{pose[i]:+.3f}" for i in BRAS[cote])
        poignet = " ".join(f"{pose[i]:+.3f}" for i in POIGNETS[cote])
        print(f"   {cote:5s} bras {bras} | poignet {poignet} | pince {pose[PINCES[cote]]:.3f}", flush=True)


def _delai(pont: PontMains, but: dict[int, float]) -> float:
    publie = pont.pose_publiee()
    return 5.0 + max(abs(publie[i] - q) / pont.vitesse[i] for i, q in but.items())


def _aller(pont: PontMains, but: dict[int, float], quoi: str) -> bool:
    print(f"[G1D] {quoi}…", flush=True)
    pont.viser_pose(but)
    ok = pont.attendre(but, tolerance=0.01, delai_s=_delai(pont, but))
    print(f"[G1D] {quoi} : {'atteint' if ok else 'NON ATTEINT dans le délai'}", flush=True)
    return ok


def _retour(pont: PontMains, depart: dict[int, float]) -> None:
    """Poignets et pinces d'abord, puis bras : lentement vers la pose de départ mesurée. Puis arrêt."""
    if not pont.vivant():
        print(
            "[G1D] le fil de publication est arrêté : AUCUN retour possible, tenir l'arrêt d'urgence",
            flush=True,
        )
        return
    try:
        _aller(pont, {i: depart[i] for i in TELEOP}, "retour poignets et pinces à la pose de départ")
        _aller(pont, {i: depart[i] for i in POSTURE}, "retour des bras à la pose de départ")
    except KeyboardInterrupt:
        print("[G1D] retour interrompu : la publication s'arrête maintenant", flush=True)


class Verificateur:
    """Mesures de l'autotest (simulation + source synthétique)."""

    def __init__(self, source: Any, pont: PontMains, emulateur: Any) -> None:
        """Échantillonne à chaque tour de téléop."""
        self.source, self.pont, self.emu = source, pont, emulateur
        self.precedent: dict[int, float] | None = None
        self.t_precedent = 0.0
        self.v_max = {i: 0.0 for i in TELEOP}
        self.suivi_max = {i: 0.0 for i in TELEOP}
        self.attendu: dict[int, list[float]] = {i: [] for i in TELEOP}
        self.obtenu: dict[int, list[float]] = {i: [] for i in TELEOP}
        self.derive_perte = 0.0
        self.pose_perte: dict[int, float] | None = None
        self.hors_bornes = 0

    def mesurer(self) -> None:
        """Un échantillon."""
        t = time.monotonic()
        publie = self.pont.pose_publiee()
        etat = self.emu.etat()
        # Vitesse de consigne mesurée sur des fenêtres d'au moins 100 ms (une période de publication près).
        if self.precedent is None:
            self.precedent, self.t_precedent = publie, t
        elif t - self.t_precedent >= 0.1:
            for i in TELEOP:
                v = abs(publie[i] - self.precedent[i]) / (t - self.t_precedent)
                self.v_max[i] = max(self.v_max[i], v)
            self.precedent, self.t_precedent = publie, t
        ts = t - self.source.t0
        angles = self.source.angles(ts)
        # Corrélation main/consigne avant la perte seulement : au retour, la référence est recaptée.
        avant_perte = ts < self.source.perte[0]
        for i in TELEOP:
            self.suivi_max[i] = max(self.suivi_max[i], abs(etat.q[i] - publie[i]))
        for cote in ("left", "right"):
            for k, i in enumerate(POIGNETS[cote]):
                if avant_perte:
                    self.attendu[i].append(angles[k])
                    self.obtenu[i].append(publie[i])
            if avant_perte:  # écart grand = main ouverte = pince ouverte = q grand
                self.attendu[PINCES[cote]].append(self.source.ecart(ts))
                self.obtenu[PINCES[cote]].append(publie[PINCES[cote]])
        for i in TELEOP:
            e = TABLE[i]
            if not e.borne_basse - 1e-6 <= publie[i] <= e.borne_haute + 1e-6:
                self.hors_bornes += 1
        perte = self.source.perte
        if perte[0] + 0.5 <= ts < perte[1]:
            if self.pose_perte is None:
                self.pose_perte = {i: publie[i] for i in (*POIGNETS["left"], PINCES["left"])}
            ecarts = [abs(publie[i] - q) for i, q in self.pose_perte.items()]
            self.derive_perte = max(self.derive_perte, *ecarts)

    def conclure(self) -> int:
        """Écrit le bilan et rend le code de sortie (0 = OK)."""
        import numpy as np  # noqa: PLC0415

        echecs = []
        for i in TELEOP:
            nom = TABLE[i].articulation
            if self.v_max[i] > TABLE[i].vitesse_max * 1.08:
                echecs.append(
                    f"{nom} : vitesse de consigne {self.v_max[i]:.2f} rad/s > {TABLE[i].vitesse_max}"
                )
            a, o = np.array(self.attendu[i]), np.array(self.obtenu[i])
            corr = float(np.corrcoef(a, o)[0, 1]) if a.std() > 1e-6 and o.std() > 1e-6 else float("nan")
            print(
                f"[VERIF] {nom:24s} v_max={self.v_max[i]:.2f} rad/s  suivi_max={self.suivi_max[i]:.3f} rad  "
                f"amplitude={o.max() - o.min():.2f} rad  corrélation={corr:+.2f}",
                flush=True,
            )
            if not math.isfinite(corr) or corr < 0.8:
                echecs.append(f"{nom} : la consigne ne suit pas la main (corrélation {corr:+.2f})")
            if self.suivi_max[i] > 0.6:
                echecs.append(f"{nom} : écart mesure/consigne {self.suivi_max[i]:.2f} rad")
        if self.hors_bornes:
            echecs.append(f"{self.hors_bornes} consignes hors bornes")
        print(f"[VERIF] dérive pendant la perte de la main gauche : {self.derive_perte:.4f} rad", flush=True)
        if self.derive_perte > 0.05:
            echecs.append("la main perdue n'a pas été tenue")
        if self.pont.n_erreurs:
            echecs.append(f"{self.pont.n_erreurs} erreurs dans le pont")
        print(
            f"[VERIF] plus grand écart entre deux publications : {self.pont.pire_ecart_s * 1000:.1f} ms",
            flush=True,
        )
        if self.pont.pire_ecart_s > 0.1:
            echecs.append("publication irrégulière (> 100 ms)")
        for e in echecs:
            print(f"[VERIF] ÉCHEC : {e}", flush=True)
        print("[VERIF] OK" if not echecs else f"[VERIF] {len(echecs)} échec(s)", flush=True)
        return 1 if echecs else 0


def lancer_fenetre_cameras(hote: str, config: str | None) -> subprocess.Popen | None:
    """Ouvre la fenêtre des caméras dans un processus séparé. Un échec est écrit, la téléop continue."""
    commande = [sys.executable, "-m", "g1d_mains.cameras", "--hote", hote]
    if config:
        commande += ["--config", str(Path(config).resolve())]
    try:
        proc = subprocess.Popen(commande, cwd=Path(__file__).resolve().parents[1])
    except OSError as e:
        print(f"[G1D] fenêtre des caméras impossible à ouvrir : {e!r} (la téléop continue)", flush=True)
        return None
    print(f"[G1D] fenêtre des caméras ouverte (service d'images {hote}, processus {proc.pid})", flush=True)
    return proc


def fermer_fenetre_cameras(proc: subprocess.Popen | None) -> None:
    """Ferme la fenêtre des caméras si elle est encore ouverte."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m g1d_mains", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--mode", choices=["sim", "sim-dds", "reel"], required=True)
    p.add_argument("--source", choices=["leap", "synthetique"], default="leap")
    p.add_argument("--interface", default=None, help="interface réseau (reel : obligatoire ; sim-dds : lo)")
    p.add_argument("--envoyer", action="store_true", help="publier vraiment (sans : dry-run)")
    p.add_argument("--sans-posture", action="store_true", help="garder les bras sur leur pose mesurée")
    p.add_argument(
        "--cotes", default="left,right", help="côtés téléopérés, ex. left (premier essai : un seul)"
    )
    p.add_argument(
        "--organes",
        default="roll,pitch,yaw,pince",
        help="organes téléopérés, ex. roll (premier essai : un seul)",
    )
    p.add_argument(
        "--echelle-amplitude", type=float, default=1.0, help="réduit l'amplitude des poignets, ]0, 1]"
    )
    p.add_argument("--headless", action="store_true", help="simulation sans fenêtre")
    p.add_argument(
        "--cameras", action="store_true", help="fenêtre des caméras tête + poignets (lecture seule)"
    )
    p.add_argument(
        "--hote-cameras", default=None, help="adresse du service d'images (défaut : YAML, section cameras)"
    )
    p.add_argument("--duree", type=float, default=None, help="arrêt automatique après N secondes de téléop")
    p.add_argument(
        "--verifier", action="store_true", help="autotest (sim + synthetique) : bilan et code de sortie"
    )
    p.add_argument(
        "--interroger-services",
        action="store_true",
        help="reel : demander (lecture seule) au sélecteur de modes si un service pilote les moteurs",
    )
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    if a.mode == "reel":
        if a.source != "leap":
            p.error("--mode reel : seule la source leap est permise")
        if not a.interface:
            p.error(
                "--mode reel : --interface est obligatoire (nous vous donnerons l'adresse et l'interface)"
            )
    if a.mode != "sim" and a.headless:
        p.error("--headless ne concerne que --mode sim")
    try:
        a.restriction = Restriction(
            cotes=tuple(x for x in a.cotes.split(",") if x),
            organes=tuple(x for x in a.organes.split(",") if x),
            echelle=a.echelle_amplitude,
        )
    except ValueError as e:
        p.error(str(e))
    if a.verifier and a.restriction != Restriction():
        p.error("--verifier s'utilise sans restriction (--cotes, --organes, --echelle-amplitude)")
    if a.verifier and not (a.mode == "sim" and a.source == "synthetique" and a.duree):
        p.error("--verifier demande --mode sim --source synthetique --duree N")
    return a


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0912, PLR0915 - séquence linéaire et lisible
    """Arme, met en posture, téléopère, puis revient à la pose de départ."""
    a = _arguments(argv)
    cfg: Config = charger(a.config)
    commandes: queue.SimpleQueue = queue.SimpleQueue()
    arret_sim = threading.Event()
    emu = viewer = fil_sim = None
    fenetre_cameras: subprocess.Popen | None = None
    cameras_sim: Any = None
    source: Any = None
    transport: Any = None
    pont: PontMains | None = None
    depart: dict[int, float] | None = None
    code = 0
    demander = a.mode == "reel"  # confirmations clavier : robot seulement (sim-dds : domaine 1)

    try:
        if a.mode == "sim":
            from g1d_mains.sim_mujoco import EmulateurG1D, TransportMuJoCo  # noqa: PLC0415

            emu = EmulateurG1D(cfg)
            transport = TransportMuJoCo(emu)
            envoyer = True
            if not a.headless:
                import mujoco.viewer  # noqa: PLC0415

                def touche(code_touche: int) -> None:
                    if 0 <= code_touche < 256 and chr(code_touche).lower() in "nofq":
                        commandes.put(chr(code_touche).lower())

                viewer = mujoco.viewer.launch_passive(emu.m, emu.d, key_callback=touche)
                with viewer.lock():
                    viewer.cam.lookat[:] = (0.15, 0.0, 1.0)
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 150.0, -20.0
            if a.cameras:
                from g1d_mains.sim_mujoco import TacheCameras  # noqa: PLC0415

                cameras_sim = TacheCameras(emu, cfg)
            fil_sim = threading.Thread(target=emu.executer, args=(arret_sim, viewer), name="sim", daemon=True)
            fil_sim.start()
        else:
            from g1d_mains.transport_dds import TransportDDS, verifier_services  # noqa: PLC0415

            if a.mode == "sim-dds":
                transport = TransportDDS(
                    int(cfg["dds"]["domaine_sim"]), a.interface or str(cfg["dds"]["interface_sim"])
                )
            else:
                if os.environ.get("RMW_IMPLEMENTATION", "") == "rmw_cyclonedds_cpp":
                    print(
                        "[G1D] ATTENTION : RMW cyclonedds + SDK Unitree (cyclonedds Python) "
                        "dans un même processus ; préférer RMW_IMPLEMENTATION=rmw_fastrtps_cpp",
                        flush=True,
                    )
                transport = TransportDDS(int(cfg["dds"]["domaine_robot"]), a.interface)
                actif = verifier_services() if a.interroger_services else None
                if actif:
                    raise RuntimeError(
                        f"un service du robot pilote les moteurs ({actif!r}) : demander au mentor de "
                        "l'arrêter. Ce programme ne le libère pas lui-même."
                    )
            envoyer = a.envoyer
        print(
            f"[G1D] mode {a.mode} | transport {transport.nom} | "
            f"{'ENVOI' if envoyer else 'DRY-RUN : rien ne sera publié'}",
            flush=True,
        )

        if a.cameras:
            defaut = cfg["cameras"]["hote_robot"] if a.mode == "reel" else cfg["cameras"]["hote_sim"]
            fenetre_cameras = lancer_fenetre_cameras(str(a.hote_cameras or defaut), a.config)
        pont = PontMains(transport, cfg, envoyer)
        depart = pont.armer()
        _afficher_pose("pose de départ MESURÉE (rad ; pince 0 = fermée) :", depart)
        if envoyer and demander:
            _confirmer("Publier rt/lowcmd en TENANT cette pose mesurée. Mentor : arrêt d'urgence en main.")
        pont.demarrer()

        if cfg["posture"]["active"] and not a.sans_posture:
            but = pose_posture(cfg)
            _afficher_pose(
                "posture de travail visée (avant-bras horizontaux, poignets au milieu) :", {**depart, **but}
            )
            if envoyer and demander:
                _confirmer(
                    f"Monter les avant-bras à l'horizontale à {cfg['posture']['vitesse_bras_rad_s']} rad/s."
                )
            if not _aller(pont, but, "mise en posture"):
                raise RuntimeError("posture non atteinte : arrêt")

        if a.source == "leap":
            from g1d_mains.sources import LeapROS  # noqa: PLC0415

            source = LeapROS()
        else:
            from g1d_mains.sources import SourceSynthetique  # noqa: PLC0415

            source = SourceSynthetique()

        teleop = TeleopMains(source, pont, cfg, restriction=a.restriction)
        print(
            f"[G1D] téléop : côtés {','.join(a.restriction.cotes)} ; "
            f"organes {','.join(a.restriction.organes)} ; amplitude des poignets x{a.restriction.echelle:g}",
            flush=True,
        )
        verif = Verificateur(source, pont, emu) if a.verifier else None
        threading.Thread(target=_lire_clavier, args=(commandes,), name="clavier", daemon=True).start()
        print("[G1D] téléop active : n = recentrer, o/f = calibrer la pince, q = quitter", flush=True)

        periode = 1.0 / float(cfg["leap"]["frequence_teleop_hz"])
        t_debut = precedent = time.monotonic()
        while True:
            maintenant = time.monotonic()
            dt, precedent = maintenant - precedent, maintenant
            if not pont.vivant():
                raise RuntimeError("le fil de publication s'est arrêté")
            if fil_sim is not None and not fil_sim.is_alive():
                print("[G1D] simulation fermée", flush=True)
                break
            if a.duree is not None and maintenant - t_debut >= a.duree:
                break
            quitter = False
            while not commandes.empty():
                c = commandes.get()
                if c == "q":
                    quitter = True
                elif c == "n":
                    teleop.recentrer()
                elif c == "o":
                    teleop.calibrer("ouvert")
                elif c == "f":
                    teleop.calibrer("ferme")
            if quitter:
                break
            teleop.pas(dt)
            if verif is not None:
                verif.mesurer()
            time.sleep(max(0.0, periode - (time.monotonic() - maintenant)))
        if verif is not None:
            code = verif.conclure()
    except KeyboardInterrupt:
        print("\n[G1D] Ctrl-C", flush=True)
    except Exception:  # noqa: BLE001 - toute panne mène au retour lent, puis à l'arrêt
        print(f"[G1D] ERREUR :\n{traceback.format_exc()}", flush=True)
        code = 2
    finally:
        if pont is not None and depart is not None and pont.vivant():
            _retour(pont, depart)
            pont.arreter()
            print(
                f"[G1D] publication arrêtée ; plus grand écart entre deux publications : "
                f"{pont.pire_ecart_s * 1000:.0f} ms ; erreurs pont : {pont.n_erreurs}",
                flush=True,
            )
        if source is not None:
            source.fermer()
        if transport is not None:
            transport.fermer()
        arret_sim.set()
        if fil_sim is not None:
            fil_sim.join(timeout=2.0)
        if viewer is not None:
            viewer.close()
        if cameras_sim is not None:
            cameras_sim.fermer()
        fermer_fenetre_cameras(fenetre_cameras)
    return code


if __name__ == "__main__":
    sys.exit(main())
