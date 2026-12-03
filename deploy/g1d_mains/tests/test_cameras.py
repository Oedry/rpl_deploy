"""Caméras : config du service d'images, réception, mosaïque, caméras simulées, lancement de la fenêtre.

pyzmq est remplacé par un faux module en mémoire (mêmes appels, sans réseau).
"""

from __future__ import annotations

import sys
import threading
import time
import types

import numpy as np
import pytest

from g1d_mains import cameras as cam
from g1d_mains import serveur_cameras as srv
from g1d_mains.config import charger
from g1d_mains.tests.conftest import DEPLOY

# --------------------------------------------------------------------------------------- faux pyzmq


def _faux_zmq() -> types.ModuleType:
    z = types.ModuleType("zmq")
    z.SUB, z.PUB, z.REQ, z.REP = "SUB", "PUB", "REQ", "REP"
    z.CONFLATE, z.RCVHWM, z.SNDHWM, z.LINGER, z.SUBSCRIBE = 1, 2, 3, 4, 5
    z.POLLIN, z.NOBLOCK = 1, 1

    class Again(Exception):  # noqa: N818 - nom imposé par pyzmq
        pass

    z.Again = Again
    lies: dict[str, Socket] = {}

    class Socket:
        def __init__(self, sorte):
            self.sorte, self.boite, self.pairs, self.ferme = sorte, [], [], False
            self.verrou = threading.Lock()

        def setsockopt(self, *_):
            pass

        def bind(self, adresse):
            lies[adresse] = self

        def connect(self, adresse):
            if adresse in lies:
                lies[adresse].pairs.append(self)
                self.pairs.append(lies[adresse])

        def send(self, donnees, *_):
            for p in self.pairs:
                with p.verrou:
                    p.boite = [donnees] if p.sorte == "SUB" else [*p.boite, donnees]

        def poll(self, delai_ms, *_):
            fin = time.monotonic() + delai_ms / 1000
            while time.monotonic() < fin:
                if self.boite:
                    return 1
                time.sleep(0.002)
            return 0

        def recv(self, *_):
            with self.verrou:
                return self.boite.pop(0)

        def recv_json(self):
            import json

            return json.loads(self.recv())

        def close(self):
            self.ferme = True

    class Context:
        _instance = None

        @classmethod
        def instance(cls):
            cls._instance = cls._instance or cls()
            return cls._instance

        def socket(self, sorte):
            return Socket(sorte)

    z.Context = Context
    return z


@pytest.fixture
def zmq_factice(monkeypatch):
    z = _faux_zmq()
    monkeypatch.setitem(sys.modules, "zmq", z)
    return z


# --------------------------------------------------------------------------------------- config


def test_config_teleimager_20_et_21():
    v20 = {
        "camera": {
            "right_wrist_camera": {"enable_zmq": True, "zmq_port": 55557, "image_shape": [480, 640]},
            "head_camera": {"enable_zmq": True, "zmq_port": 55555, "binocular": True},
            "autre": {"enable_zmq": False, "zmq_port": 55558},
        }
    }
    flux, origine = cam.flux_depuis_config(v20, {})
    assert [f.nom for f in flux] == [
        "head_camera",
        "right_wrist_camera",
    ]  # tête d'abord, caméra éteinte exclue
    assert flux[1].forme == (480, 640) and flux[0].binoculaire and "config" in origine
    v21 = {"camera": {"left_wrist_camera": {"enable_color_zmq": True, "color_zmq_port": 55556}}}
    assert cam.flux_depuis_config(v21, {})[0][0].port == 55556


def test_sans_config_ports_par_defaut():
    flux, origine = cam.flux_depuis_config(None, {"head_camera": 55555, "left_wrist_camera": 55556})
    assert [(f.nom, f.port) for f in flux] == [("head_camera", 55555), ("left_wrist_camera", 55556)]
    assert "défaut" in origine


# --------------------------------------------------------------------------------------- images


def test_jpeg_aller_retour_et_image_illisible():
    image = srv.mire("head_camera", 1.0, 240, 320)
    assert image.shape == (240, 320, 3)
    decode = cam.decoder_jpeg(srv.encoder_jpeg(image))
    assert decode.shape == (240, 320, 3) and np.abs(decode.astype(int) - image).mean() < 10
    assert cam.decoder_jpeg(b"pas une image") is None and cam.decoder_jpeg(None) is None


def test_mosaique_tete_en_haut_poignets_en_dessous():
    img = srv.mire("x", 0.0, 240, 320)
    vues = {n: (img, 0.1, 10.0) for n in cam.ORDRE}
    m = cam.composer_mosaique(vues, 960, perime_s=1.0)
    assert m.shape == (360 + 360, 960, 3)


def _etats(monkeypatch):
    """Enregistre (titre, état, alerte) de chaque vignette dessinée."""
    etats = []
    vraie = cam._vignette

    def espion(image, largeur, hauteur, titre, etat, alerte):
        etats.append((titre, etat, alerte))
        return vraie(image, largeur, hauteur, titre, etat, alerte)

    monkeypatch.setattr(cam, "_vignette", espion)
    return etats


def test_mosaique_signale_l_absence_d_image(monkeypatch):
    etats = _etats(monkeypatch)
    img = srv.mire("x", 0.0, 240, 320)
    cam.composer_mosaique({"head_camera": (img, 5.0, 0.0), "left_wrist_camera": (img, 0.1, 12.0)}, 960, 1.0)
    assert etats == [
        ("tete", "figee depuis 5.0 s", True),
        ("poignet gauche", "12.0 img/s", False),
        ("poignet droit", "aucune image", True),
    ]


# --------------------------------------------------------------------------------------- réseau (faux)


def test_service_de_test_et_reception(zmq_factice):
    cfg = charger()
    serveur = srv.depuis_config(cfg)
    try:
        config = cam.lire_config("127.0.0.1", 60000, 0.5)
        assert set(config["camera"]) == {"head_camera", "left_wrist_camera", "right_wrist_camera"}
        flux, _ = cam.flux_depuis_config(config, {})
        abonnes = [cam.AbonneCamera("127.0.0.1", f) for f in flux]
        for a in abonnes:
            a.start()
        for k in range(5):
            for f in flux:
                serveur.publier(f.nom, srv.mire(f.nom, k * 0.1, 240, 320))
            time.sleep(0.05)
        for a in abonnes:
            jpeg, numero, age, fps = a.derniere()
            assert numero >= 1 and age < 1.0 and fps > 0
            assert cam.decoder_jpeg(jpeg).shape == (240, 320, 3)
            a.arreter()
    finally:
        serveur.fermer()


def test_config_sans_reponse_rend_none(zmq_factice):
    assert cam.lire_config("192.0.2.1", 60000, 0.05) is None


def test_fenetre_complete_sans_ecran(zmq_factice, monkeypatch):
    import cv2

    etats = _etats(monkeypatch)
    affichees = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "imshow", lambda nom, img: affichees.append(img.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: time.sleep(ms / 1000) or -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    cfg = charger()
    serveur = srv.depuis_config(cfg)
    arret = threading.Event()

    def diffuser():
        while not arret.is_set():
            for nom in cfg["cameras"]["flux"]:
                serveur.publier(nom, srv.mire(nom, 0.0, 240, 320))
            time.sleep(0.05)

    fil = threading.Thread(target=diffuser, daemon=True)
    fil.start()
    try:
        assert cam.executer("127.0.0.1", cfg, duree_s=0.5) == 0
    finally:
        arret.set()
        serveur.fermer()
    assert affichees and affichees[-1].shape == (720, 960, 3)
    assert [alerte for _, _, alerte in etats[-3:]] == [False, False, False]  # les trois caméras affichées


# --------------------------------------------------------------------------------------- simulation


def test_cameras_ajoutees_au_mjcf():
    cfg = charger()
    chemin = cfg.chemin_relatif(cfg["sim"]["scene"])
    texte = sim_texte = chemin.read_text(encoding="utf-8")
    from g1d_mains.sim_mujoco import ajouter_cameras

    texte = ajouter_cameras(sim_texte, cfg["cameras"]["sim"]["montages"])
    for nom, corps in (
        ("head_camera", "head_link"),
        ("left_wrist_camera", "left_dex1_camera_link"),
        ("right_wrist_camera", "right_dex1_camera_link"),
    ):
        i_corps = texte.index(f'<body name="{corps}"')
        i_cam = texte.index(f'<camera name="{nom}"')
        assert i_corps < i_cam < texte.index("</body>", i_corps)  # à l'intérieur du bon corps
    with pytest.raises(RuntimeError, match="absent"):
        ajouter_cameras(
            sim_texte,
            {"x": {"corps": "nexiste_pas", "pos": [0, 0, 0], "xyaxes": [1, 0, 0, 0, 1, 0], "fovy": 60}},
        )


# --------------------------------------------------------------------------------------- lanceur


def test_lanceur_ouvre_et_ferme_la_fenetre(monkeypatch):
    from g1d_mains import __main__ as lanceur

    vus = {}

    class FauxProc:
        pid = 1234

        def __init__(self, commande, cwd):
            vus["commande"], vus["cwd"] = commande, cwd
            self.termine = False

        def poll(self):
            return 0 if self.termine else None

        def terminate(self):
            self.termine = True

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(lanceur.subprocess, "Popen", FauxProc)
    proc = lanceur.lancer_fenetre_cameras("192.168.123.164", None)
    assert vus["commande"][1:] == ["-m", "g1d_mains.cameras", "--hote", "192.168.123.164"]
    assert vus["cwd"] == DEPLOY
    lanceur.fermer_fenetre_cameras(proc)
    assert proc.termine
