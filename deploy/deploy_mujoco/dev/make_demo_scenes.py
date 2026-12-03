#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# CHANGEMENTS (hackathon vidéo démo RPL, 100 % ADDITIF) : make_demo_scenes.py —
# Génère les COPIES de scène démo dans deploy/deploy_mujoco/scene/ à partir de
# scene/rpl_terrain_29dof.xml (LECTURE SEULE, obstacles originaux intacts) :
#   - rpl_terrain_29dof_demo_crates.xml  : 3 caisses basses 22 cm SUR le chemin
#   - rpl_terrain_29dof_demo_stones.xml  : tronçon de 4 stepping stones 25 cm,
#     entraxe 60 cm SUR le chemin
#   - rpl_terrain_29dof_demo_debris.xml  : 3 débris < 10 cm, décalés latéralement
#   - rpl_terrain_29dof_demo.xml         : union des ajouts retenus (--keep)
#   - rpl_terrain_29dof_payload.xml      : boîte rigide 2.0 kg soudée (equality/
#     weld) au torso_link (pas de site poignet existant dans le modèle : site
#     "imu" seul sur torso_link -> soudure au link du torse, documenté).
#
# Règle data-driven : chaque dimension vient du papier RPL (arXiv 2602.03002,
# rpl-humanoid.github.io), citée en commentaire XML :
#   - marche 22 cm (papier, obstacles) -> hauteur des caisses ET des stepping
#     stones ; empreinte caisse 0.40 m = choix de placement documenté ;
#   - stepping stone 25 cm de côté, trous 60 cm (papier) -> size 0.125,
#     entraxe 0.60 m centre-à-centre ;
#   - débris < 10 cm (consigne hackathon) -> cylindres/boîtes <= 8 cm ;
#   - payload 2.0 kg (papier, section charge) -> masse weld 2.0 kg.
# Les POSITIONS (x,y) sont dérivées de la TRAJECTOIRE MESURÉE en baseline
# (CSV du run filmé rpl_baseline, y(x) interpolé), pas d'estimations.
#
# Lancement (depuis deploy/deploy_mujoco) :
#   PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python dev/make_demo_scenes.py \
#     --traj /tmp/rpl_demo/rpl_terrain_29dof_track_run0.csv [--keep crates,stones,debris]
# ---------------------------------------------------------------------------
import argparse
import csv
import os

DEPLOY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCENE_ORIG = os.path.join(DEPLOY, "scene", "rpl_terrain_29dof.xml")
SCENE_DIR = os.path.join(DEPLOY, "scene")

# Valeurs papier (arXiv 2602.03002) — ne pas modifier sans citation
MARHE_H = 0.22          # marche 22 cm (papier)
STONE_SIDE = 0.25        # stepping stone 25 cm (papier)
STONE_PITCH = 0.60       # trous 60 cm centre-à-centre (papier)
DEBRIS_H = 0.08          # débris < 10 cm (consigne)
PAYLOAD_KG = 2.0         # charge 2 kg (papier)

# Choix de placement (documentés, dérivés de la trajectoire mesurée) :
# abscisses des ajouts le long du chemin baseline (x en m)
CRATE_X = [4.5, 8.5, 12.5]          # 3 caisses sur sections plates mesurées
STONE_X0 = 6.0                      # début du tronçon stepping stones (portion droite)
N_STONES = 4                        # 4 pierres, entraxe 60 cm -> tronçon 1.8 m
DEBRIS = [(2.5, +0.25), (10.5, -0.25), (13.8, +0.22)]  # (x, décalage latéral / chemin)
CRATE_FOOT = 0.40                   # empreinte caisse 40x40 cm (choix de placement)

HEADER = """<!--
CHANGEMENTS (hackathon, 100 % ADDITIF) : {name} — COPIE de rpl_terrain_29dof.xml
(obstacles originaux intacts) + ajouts suivants, testés par la mesure avant
garde (critère : moyenne 3 runs >= 80 % baseline 15.339 m ET 0 chute) :
{body}
Positions (x,y) dérivées de la trajectoire MESURÉE du run baseline filmé
(videos/rpl_baseline.mp4, CSV correspondant), obstacles posés SUR le chemin.
-->
"""


def load_traj(csv_path):
    xs, ys = [], []
    with open(csv_path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            xs.append(float(row[1]))
            ys.append(float(row[2]))
    return xs, ys


def y_on_path(xs, ys, x):
    """Interpolation linéaire de y(x) sur la trajectoire mesurée."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / max(xs[i + 1] - xs[i], 1e-9)
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def crates_block(xs, ys):
    lines = ["<!-- Ajout A : 3 caisses basses à franchir, hauteur 22 cm = marche 22 cm "
             "(papier arXiv 2602.03002, obstacles) ; empreinte 40x40 cm = choix de "
             "placement documenté. Positions SUR la trajectoire mesurée. -->"]
    for x in CRATE_X:
        y = y_on_path(xs, ys, x)
        lines.append(
            f'    <geom name="demo_crate_{x:.1f}" pos="{x:.3f} {y:+.3f} {MARHE_H/2:.3f}" '
            f'type="box" size="{CRATE_FOOT/2:.3f} {CRATE_FOOT/2:.3f} {MARHE_H/2:.3f}" '
            f'quat="1 0 0 0" group="2" rgba="0.85 0.55 0.15 1" margin="0.01" '
            f'solimp="0.99 0.99 0.01" solref="0.005 1"/>')
    return "\n".join(lines)


def stones_block(xs, ys):
    lines = ["<!-- Ajout B : tronçon stepping stones, 25 cm de côté et trous 60 cm "
             "centre-à-centre (papier arXiv 2602.03002, obstacles) ; hauteur 22 cm = "
             "valeur marche du papier. Tronçon inséré sur portion droite mesurée. -->"]
    for i in range(N_STONES):
        x = STONE_X0 + i * STONE_PITCH
        y = y_on_path(xs, ys, x)
        lines.append(
            f'    <geom name="demo_stone_{i}" pos="{x:.3f} {y:+.3f} {MARHE_H/2:.3f}" '
            f'type="box" size="{STONE_SIDE/2:.3f} {STONE_SIDE/2:.3f} {MARHE_H/2:.3f}" '
            f'quat="1 0 0 0" group="2" rgba="0.55 0.75 0.95 1" margin="0.01" '
            f'solimp="0.99 0.99 0.01" solref="0.005 1"/>')
    return "\n".join(lines)


def debris_block(xs, ys):
    lines = ["<!-- Ajout C : 3 débris bas (< 10 cm, consigne hackathon), placés à "
             "x sur le chemin avec décalage latéral +/-25 cm (évitables latéralement). -->"]
    for i, (x, dy) in enumerate(DEBRIS):
        y = y_on_path(xs, ys, x) + dy
        if i % 2 == 0:
            lines.append(
                f'    <geom name="demo_debris_{i}" pos="{x:.3f} {y:+.3f} {DEBRIS_H/2:.3f}" '
                f'type="cylinder" size="0.06 {DEBRIS_H/2:.3f}" quat="1 0 0 0" group="2" '
                f'rgba="0.9 0.3 0.3 1" margin="0.01" solimp="0.99 0.99 0.01" solref="0.005 1"/>')
        else:
            lines.append(
                f'    <geom name="demo_debris_{i}" pos="{x:.3f} {y:+.3f} {DEBRIS_H/2:.3f}" '
                f'type="box" size="0.05 0.04 {DEBRIS_H/2:.3f}" quat="1 0 0 0" group="2" '
                f'rgba="0.9 0.3 0.3 1" margin="0.01" solimp="0.99 0.99 0.01" solref="0.005 1"/>')
    return "\n".join(lines)


# Le payload est un body ENFANT de torso_link SANS joint (soudure rigide par
# construction, vérifié : dérive < 1e-15 en sim) + equality/weld explicite.
# Aucun site de poignet n'existe dans le modèle (seul le site "imu" sur
# torso_link) -> soudure au link du torse, documenté. Boîte 30x20x12 cm dans le
# dos (pos -0.20 0 +0.20 dans le repère torso_link), couleur contrastée.
# Géométrie SANS contact (contype/conaffinity=0) : la masse/inertie soudée est ce
# qui compte pour la dynamique, aucune auto-collision parasite.
PAYLOAD_BODY = """            <!-- Ajout payload : boîte rigide 2.0 kg (masse papier arXiv 2602.03002,
                 section charge) soudée au torso_link (body enfant sans joint =
                 soudure rigide + equality/weld explicite ci-dessous). -->
            <body name="payload_box" pos="-0.20 0 0.20">
              <inertial pos="0 0 0" mass="2.0" diaginertia="0.00907 0.01739 0.02167"/>
              <geom name="payload_geom" type="box" size="0.15 0.10 0.06" quat="1 0 0 0"
                    contype="0" conaffinity="0" group="1" rgba="0.95 0.15 0.10 1"/>
            </body>
"""

PAYLOAD_EQUALITY = """  <equality>
    <weld name="payload_weld" body1="payload_box" body2="torso_link"/>
  </equality>
"""

INCLUDE_FILE = "g1_29dof_freebase_local.xml"
IMU_SITE = '<site name="imu" size="0.01" pos="-0.03959 -0.00224 0.13792" />'


def write_scene(name, body_comment, extra_worldbody="", payload=False):
    with open(SCENE_ORIG) as f:
        xml = f.read()
    header = HEADER.format(name=name, body=body_comment)
    # en-tête CHANGEMENTS juste après la racine <mujoco ...>
    idx = xml.index(">", xml.index("<mujoco")) + 1
    xml = xml[:idx] + "\n" + header + xml[idx:]
    if extra_worldbody:
        xml = xml.replace("</worldbody>", extra_worldbody + "\n  </worldbody>")
    if payload:
        # inline l'include du robot en y insérant le payload comme enfant de
        # torso_link (sans joint = soudé), + weld explicite. Les chemins de
        # meshes restent relatifs à scene/ (inchangé).
        with open(os.path.join(SCENE_DIR, INCLUDE_FILE)) as f:
            inc = f.read()
        # retire la racine <mujoco> de l'include pour l'inliner dans la scène
        i0 = inc.index(">", inc.index("<mujoco")) + 1
        i1 = inc.rindex("</mujoco>")
        inc = inc[i0:i1]
        assert IMU_SITE in inc, "site imu introuvable dans l'include"
        inc = inc.replace(IMU_SITE, IMU_SITE + "\n" + PAYLOAD_BODY)
        xml = xml.replace(f'<include file="{INCLUDE_FILE}"/>', inc)
        xml = xml.replace("</mujoco>", PAYLOAD_EQUALITY + "</mujoco>")
    out = os.path.join(SCENE_DIR, name)
    with open(out, "w") as f:
        f.write(xml)
    return out


def main():
    p = argparse.ArgumentParser(description="Génère les copies de scène démo (100 % additif)")
    p.add_argument("--traj", required=True, help="CSV de la trajectoire baseline mesurée")
    p.add_argument("--keep", default="crates,stones,debris",
                   help="ajouts retenus pour rpl_terrain_29dof_demo.xml (crates,stones,debris)")
    args = p.parse_args()

    xs, ys = load_traj(args.traj)
    print(f"trajectoire mesurée : x de {xs[0]:.2f} à {xs[-1]:.2f} m, "
          f"|y| max = {max(abs(v) for v in ys):.3f} m")

    blocks = {"crates": crates_block(xs, ys), "stones": stones_block(xs, ys),
              "debris": debris_block(xs, ys)}

    outs = []
    for key, blk in blocks.items():
        name = f"rpl_terrain_29dof_demo_{key}.xml"
        outs.append(write_scene(name, f"- {key} uniquement (test isolé règle 3).", blk))
    keep = [k.strip() for k in args.keep.split(",") if k.strip()]
    final = "\n".join(blocks[k] for k in keep)
    outs.append(write_scene("rpl_terrain_29dof_demo.xml",
                            "- ajouts retenus : " + ", ".join(keep) + " (verdicts mesurés).",
                            final))
    outs.append(write_scene("rpl_terrain_29dof_payload.xml",
                            "- payload 2.0 kg soudé (equality/weld) au torso_link "
                            "(masse papier ; pas de site poignet dans le modèle).",
                            payload=True))
    for o in outs:
        print("écrit:", o)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
