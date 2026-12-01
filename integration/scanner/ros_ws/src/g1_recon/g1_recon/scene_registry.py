"""V4: registre central des environnements de test (sélecteur de scène).

Source de vérité unique partagée par le backend (chargement/rechargement
de scène), l'interface opérateur (cartes de sélection) et les tests.
Le navigateur ne transmet jamais de chemin : uniquement des identifiants
du registre.

Résolution de la scène active (current_scene_xml), dans l'ordre :
1. G1_SCENE_XML (mécanisme de secours/compatibilité : la session entière
   est alors verrouillée sur cette scène) ;
2. le fichier de sélection de session (écrit par l'interface opérateur) ;
3. la scène par défaut (boîte de calibration).

Aucune scène existante n'est modifiée : les scènes V4 manquantes sont
recomposées à l'identique de façon déterministe (v4_scenes.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[3]
DEFAULT_SCENE_XML = str(PACKAGE_DIR.parent / "models" / "g1_pipeline_test.xml")

V3_SCENES_DIR = REPO_ROOT / "data" / "v3_scenes"
V4_SCENES_DIR = REPO_ROOT / "data" / "v4_scenes"
PREVIEWS_DIR = REPO_ROOT / "data" / "scene_previews"
RICO_SCENE_ID = "rico"
RICO_SCENE_XML = PACKAGE_DIR.parents[5] / \
    "deploy" / "deploy_mujoco" / "scene" / "rico_scene_g1_43dof_static.xml"


def selection_path():
    """Fichier de sélection de session (surchargable pour les tests)."""
    override = os.environ.get("G1_SCENE_SELECTION")
    if override:
        return Path(override)
    return REPO_ROOT / "data" / "session" / "scene_selection.json"


# Ordre d'affichage voulu dans la console (les ids inconnus passent à la fin,
# tri alphabétique). Difficulté 1 = facile, 2 = moyen, 3 = complexe.
_META = {
    "box_simple": {
        "name": "Single box",
        "description": "Original calibration scene: isolated red box "
                       "on a flat floor.",
        "difficulty": 1,
        "elements": ["boîte", "sol plat"],
        "category": "calibration",
    },
    "f1_sol": {
        "name": "Object on floor",
        "description": "Target box sitting directly on the floor, no "
                       "support, no obstacle.",
        "difficulty": 1,
        "elements": ["boîte", "sol plat"],
        "category": "test V4",
    },
    "f2_socle": {
        "name": "Object on pedestal",
        "description": "Target cylinder on a pedestal: the bottom face "
                       "is declared unobservable.",
        "difficulty": 2,
        "elements": ["cylindre", "socle"],
        "category": "test V4",
    },
    "f3_socle_obstacle_lateral": {
        "name": "Pedestal + side obstacle",
        "description": "Target on pedestal with a cube blocking the "
                       "route sectors on one side.",
        "difficulty": 2,
        "elements": ["cylindre", "socle", "obstacle cube"],
        "category": "test V4",
    },
    "f4_obstacles_multiples": {
        "name": "Multiple obstacles",
        "description": "Several obstacles around the target: blocked "
                       "arcs, recovery from far viewpoints.",
        "difficulty": 3,
        "elements": ["cylindre", "socle", "3 obstacles"],
        "category": "test V4",
    },
    "f5_tailles_variees": {
        "name": "Varied object sizes",
        "description": "Small target near two distractors: tests "
                       "selection and crop precision.",
        "difficulty": 2,
        "elements": ["3 objets", "sol plat"],
        "category": "test V4",
    },
    "f6_masque_partiel": {
        "name": "Partial occlusion",
        "description": "Low obstacle in front of the target: the lower "
                       "band is hidden, recovery views expected.",
        "difficulty": 2,
        "elements": ["cylindre", "socle", "obstacle bas"],
        "category": "test V4",
    },
    "f7_irregulier": {
        "name": "Irregular object",
        "description": "Ellipsoid directly on the floor: curved "
                       "surfaces, grazing bottom edge, no sharp edges.",
        "difficulty": 2,
        "elements": ["ellipsoïde", "sol plat"],
        "category": "test V4",
    },
    "f8_encombre": {
        "name": "Cluttered scene",
        "description": "Five obstacles around the target; clearance "
                       "circles overlap: clean stop expected.",
        "difficulty": 3,
        "elements": ["cylindre", "socle", "5 obstacles"],
        "category": "test V4",
    },
    "f9_realiste_socle": {
        "name": "Realistic object on pedestal",
        "description": "Textured library object (mug: handle and "
                       "concavity) on a pedestal.",
        "difficulty": 3,
        "elements": ["objet réaliste", "socle"],
        "category": "test V4",
    },
    "f10_mixte": {
        "name": "Mixed scene",
        "description": "Target on pedestal surrounded by three "
                       "distractors of different sizes and shapes.",
        "difficulty": 3,
        "elements": ["cylindre", "socle", "3 distracteurs"],
        "category": "test V4",
    },
    "n1_socle": {
        "name": "Pedestal validation (n1)",
        "description": "V3-D validation scene: cylinder on pedestal "
                       "with a blocking cube (milestone trial 7).",
        "difficulty": 2,
        "elements": ["cylindre", "socle", "obstacle cube"],
        "category": "validation V3",
    },
    "n2_obstacles": {
        "name": "Obstacle validation (n2)",
        "description": "V3 validation scene: target, wall, cylinder, "
                       "low block and ellipsoid.",
        "difficulty": 3,
        "elements": ["cylindre", "socle", "4 obstacles"],
        "category": "validation V3",
    },
    "n3_encombre": {
        "name": "Clutter validation (n3)",
        "description": "V3 validation scene: target on a table with a "
                       "neighbour on the table, a floor crate and a wall.",
        "difficulty": 3,
        "elements": ["cylindre", "table", "3 obstacles"],
        "category": "validation V3",
    },
}

_DISPLAY_ORDER = [
    "box_simple", "f1_sol", "f2_socle", "f3_socle_obstacle_lateral",
    "f4_obstacles_multiples", "f5_tailles_variees", "f6_masque_partiel",
    "f7_irregulier", "f8_encombre", "f9_realiste_socle", "f10_mixte",
    "n1_socle", "n2_obstacles", "n3_encombre",
]


def _entry_for_xml(xml_path: Path, source: str):
    scene_id = xml_path.parent.name if source != "default" else "box_simple"
    meta = _META.get(scene_id, {})
    preview = PREVIEWS_DIR / f"{scene_id}.png"
    return {
        "id": scene_id,
        "name": meta.get("name", scene_id),
        "description": meta.get(
            "description", "Test environment detected in the project."),
        "difficulty": meta.get("difficulty", 2),
        "elements": meta.get("elements", []),
        "category": meta.get("category", source),
        "xml": str(xml_path),
        "preview": str(preview) if preview.is_file() else None,
        "has_ground_truth": (xml_path.parent / "ground_truth.yaml").is_file(),
        "source": source,
    }


def _rico_entry():
    return {
        "id": RICO_SCENE_ID,
        "name": "RICO",
        "description": "Scène de métro RICO avec G1 43 DoF et mains Dex3-1.",
        "difficulty": 3,
        "elements": ["station de métro", "G1 43 DoF", "mains Dex3-1"],
        "category": "RICO",
        "xml": str(RICO_SCENE_XML),
        "preview": None,
        "has_ground_truth": False,
        "source": "repo",
    }


def _composed_scene_on_disk(name: str):
    """Chemin du XML d'une scène composée, en la recomposant si absente.

    La composition est déterministe (v3_scenes/v4_scenes, graine fixe) :
    reconstruire une scène manquante donne exactement le même XML, sans
    toucher models/.
    """
    for module_name, base in (("g1_recon.v4_scenes", V4_SCENES_DIR),
                              ("g1_recon.v3_scenes", V3_SCENES_DIR)):
        xml_path = base / name / "scene.xml"
        if xml_path.is_file():
            return xml_path
    for module_name in ("g1_recon.v4_scenes", "g1_recon.v3_scenes"):
        try:
            module = __import__(module_name, fromlist=["build"])
            builder = getattr(module, "build_v4_scene", None) \
                or getattr(module, "build_v3_scene", None)
            built, _gt = builder(name)
            return Path(built)
        except Exception:
            continue
    return None


def available_scenes():
    """Scènes réellement utilisables, triées pour l'affichage console.

    Une scène n'apparaît que si son scene.xml existe (ou a pu être recomposé
    de façon déterministe pour les scènes V4). Aucune scène inventée.
    """
    entries = [_entry_for_xml(Path(DEFAULT_SCENE_XML), "default")]
    for source, base in (("v3", V3_SCENES_DIR), ("v4", V4_SCENES_DIR)):
        if not base.is_dir():
            continue
        for xml_path in sorted(base.glob("*/scene.xml")):
            entries.append(_entry_for_xml(xml_path, source))
    # Les scènes composées sont déterministes : une scène déclarée mais
    # absente du disque est recomposée à l'identique (graine fixe) au lieu
    # de disparaître du sélecteur.
    for scene_id in ("f7_irregulier", "n3_encombre"):
        if any(entry["id"] == scene_id for entry in entries):
            continue
        xml_path = _composed_scene_on_disk(scene_id)
        if xml_path is not None:
            source = "v4" if "v4_scenes" in str(xml_path) else "v3"
            entries.append(_entry_for_xml(Path(xml_path), source))

    def order_key(entry):
        try:
            return (0, _DISPLAY_ORDER.index(entry["id"]))
        except ValueError:
            return (1, entry["id"])

    return sorted(entries, key=order_key)


def selectable_scenes():
    """Seule scène proposée dans le poste opérateur G1 Scanner."""
    if not RICO_SCENE_XML.is_file():
        raise FileNotFoundError(f"Scène RICO introuvable : {RICO_SCENE_XML}")
    return [_rico_entry()]


def scene_by_id(scene_id: str):
    """Entrée du registre pour un identifiant, ou None si inconnue."""
    if not scene_id:
        return None
    if scene_id == RICO_SCENE_ID:
        return _rico_entry() if RICO_SCENE_XML.is_file() else None
    for entry in available_scenes():
        if entry["id"] == scene_id:
            return entry
    return None


def scene_xml_for_id(scene_id: str) -> str:
    """Chemin XML d'un identifiant du registre (KeyError si inconnu)."""
    entry = scene_by_id(scene_id)
    if entry is None:
        raise KeyError(f"scène inconnue : {scene_id}")
    return entry["xml"]


def id_for_xml(xml_path) -> str | None:
    """Identifiant du registre pour un chemin XML résolu (ou None)."""
    resolved = str(Path(xml_path).resolve())
    if resolved == str(RICO_SCENE_XML.resolve()):
        return RICO_SCENE_ID
    for entry in available_scenes():
        if str(Path(entry["xml"]).resolve()) == resolved:
            return entry["id"]
    return None


def load_scene_selection():
    """Identifiant de scène choisi dans l'interface, ou None."""
    path = selection_path()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    scene_id = data.get("scene_id")
    return str(scene_id) if scene_id else None


def save_scene_selection(scene_id: str):
    """Enregistre le choix de l'opérateur (refus d'un identifiant inconnu)."""
    if scene_by_id(scene_id) is None:
        raise KeyError(f"scène inconnue : {scene_id}")
    path = selection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scene_id": scene_id}) + "\n")


def clear_scene_selection_if(previous_scene_id):
    """Restaure la sélection précédente (rollback d'un changement échoué).

    previous_scene_id None -> supprime le fichier (retour au défaut).
    """
    path = selection_path()
    if previous_scene_id is None:
        try:
            path.unlink()
        except OSError:
            pass
        return
    if scene_by_id(previous_scene_id) is not None:
        save_scene_selection(previous_scene_id)


def current_scene_xml():
    """(chemin XML, source) de la scène active, selon l'ordre de résolution.

    source : 'env' (G1_SCENE_XML, session verrouillée), 'selection'
    (choix de l'opérateur), 'default' (boîte de calibration). Une sélection
    qui pointerait vers un XML disparu retombe sur la scène par défaut.
    """
    env_scene = os.environ.get("G1_SCENE_XML")
    if env_scene:
        return env_scene, "env"
    scene_id = load_scene_selection()
    if scene_id:
        entry = scene_by_id(scene_id)
        if entry is not None and Path(entry["xml"]).is_file():
            return entry["xml"], "selection"
    return DEFAULT_SCENE_XML, "default"
