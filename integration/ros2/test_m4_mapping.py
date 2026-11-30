#!/usr/bin/env python3
"""test_m4_mapping.py — tests du mapping politique -> actionneurs (M4.0).

Exécution (conteneur g1_scan:m2, depuis la racine du dépôt) :
  python3 integration/ros2/test_m4_mapping.py

Couvre :
  T1  29 dof (g1_29dof_freebase_local.xml)  : mapping 29 sorties -> ctrl 6-34
  T2  43 dof (g1_43dof_freebase_local.xml)  : idem, mains (35-48) non pilotées
  T3  scènes (rpl_terrain_29dof/43dof.xml)  : mapping valide sur les scènes réelles
  T4  écriture ctrl réelle : base libre (0-5) intacte, actionneurs de main intacts
  T5  joint absent   -> RplMappingError explicite
  T6  actionneur ambigu -> RplMappingError explicite (mini-modèle synthétique)
  T7  régression bug historique : l'écriture positionnelle ctrl[:29] touche la base
      libre, le mapping validé jamais.
"""

import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "deploy", "deploy_mujoco"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from rpl_actuators import RplMappingError, build_rpl_actuator_mapping  # noqa: E402

RESULTS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail and not cond else ""), flush=True)


def tau_test(m) -> np.ndarray:
    """Vecteur de commande reconnaissable (1..n) dans le ctrlrange de chaque actionneur."""
    n = 29
    tau = np.linspace(-0.5, 0.5, n)
    lo, hi = m.actuator_ctrlrange[6:35, 0], m.actuator_ctrlrange[6:35, 1]
    return np.clip(tau, lo, hi)


def main() -> int:
    from rpl_lane import BODY_JOINT_NAMES

    base = "deploy/deploy_mujoco/scene/"
    models = {
        "29dof": base + "g1_29dof_freebase_local.xml",
        "43dof": base + "g1_43dof_freebase_local.xml",
        "scene29": base + "rpl_terrain_29dof.xml",
        "scene43": base + "rpl_terrain_43dof.xml",
    }

    for tag, path in models.items():
        m = mujoco.MjModel.from_xml_path(path)
        mp = build_rpl_actuator_mapping(m, BODY_JOINT_NAMES)
        ci = mp.ctrl_idx
        check(f"T1/T3 {tag}: 29 sorties mappées", len(ci) == 29 and np.all(ci >= 0), str(ci))
        check(f"T1/T3 {tag}: indices uniques", len(set(ci.tolist())) == 29)
        check(f"T1/T3 {tag}: base libre protégée",
              set(mp.base_actuator_ids) == {0, 1, 2, 3, 4, 5} and not (set(ci.tolist()) & {0, 1, 2, 3, 4, 5}),
              f"base={mp.base_actuator_ids} ctrl={ci}")
        check(f"T1/T3 {tag}: trnid == joint du contrat",
              all(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0])) == jn
                  for a, jn in zip(ci, BODY_JOINT_NAMES)))
        if tag.startswith("43") or tag == "scene43":
            hand_free = all("_hand_" not in (mp.actuator_names[i]) for i in range(29))
            check(f"T2 {tag}: aucun actionneur de main piloté par la politique", hand_free,
                  str(mp.actuator_names))
        else:
            check(f"T1 {tag}: indices = 6..34", set(ci.tolist()) == set(range(6, 35)), str(ci))

        # T4 : écriture ctrl réelle (sentinelle -3 -> tout ce qui n'est pas écrit reste à -3)
        d = mujoco.MjData(m)
        d.ctrl[:] = -3.0
        mp.apply(d, tau_test(m))
        ok_base = np.all(d.ctrl[0:6] == -3.0)
        ok_body = np.allclose(d.ctrl[6:35], tau_test(m))
        check(f"T4 {tag}: ctrl[6:35] == tau", ok_body)
        check(f"T4 {tag}: ctrl[0:6] (base libre) intacte", ok_base, str(d.ctrl[0:6]))
        if tag.startswith("43") or tag == "scene43":
            check(f"T4 {tag}: ctrl[35:49] (mains) intact", np.all(d.ctrl[35:49] == -3.0), str(d.ctrl[35:49]))

    # T5 : joint du contrat absent -> erreur explicite
    m = mujoco.MjModel.from_xml_path(models["29dof"])
    try:
        build_rpl_actuator_mapping(m, list(BODY_JOINT_NAMES)[:-1] + ["joint_inexistant"])
        check("T5 joint absent -> RplMappingError", False, "aucune erreur levée")
    except RplMappingError as e:
        check("T5 joint absent -> RplMappingError", "joint_inexistant" in str(e), str(e))

    # T6 : ambiguïté (2 actionneurs sur un même joint) -> erreur explicite
    mini = """
    <mujoco>
      <worldbody>
        <body name="b">
          <freejoint name="floating_base_joint"/>
          <geom type="sphere" size="0.1"/>
          <body name="c" pos="0 0 0.1">
            <joint name="hinge_test" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.05"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="m1" joint="hinge_test"/>
        <motor name="m2" joint="hinge_test"/>
      </actuator>
    </mujoco>
    """
    mmini = mujoco.MjModel.from_xml_string(mini)
    try:
        build_rpl_actuator_mapping(mmini, ["hinge_test"])
        check("T6 actionneur ambigu -> RplMappingError", False, "aucune erreur levée")
    except RplMappingError as e:
        check("T6 actionneur ambigu -> RplMappingError", "ambigu" in str(e).lower(), str(e))

    # T7 : régression — l'ancien chemin positionnel touchait la base libre,
    # le mapping validé jamais (mêmes tau, mêmes modèles).
    d = mujoco.MjData(m)
    d.ctrl[:] = 0.0
    tau = tau_test(m)
    d.ctrl[: tau.shape[0]] = tau          # ancien chemin run_sim 29 dof (bug)
    old_base_touched = float(np.max(np.abs(d.ctrl[0:6]))) > 0.0
    d.ctrl[:] = 0.0
    mp = build_rpl_actuator_mapping(m, BODY_JOINT_NAMES)
    mp.apply(d, tau)                      # nouveau chemin
    new_base_clean = np.all(d.ctrl[0:6] == 0.0)
    check("T7 régression: ancien chemin positionnel touche la base libre (bug démontré)",
          old_base_touched, "l'écriture ctrl[:29] devrait toucher ctrl[0:6]")
    check("T7 régression: nouveau mapping laisse la base libre à zéro", new_base_clean)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n[SUMMARY] {len(RESULTS) - n_fail}/{len(RESULTS)} PASS, {n_fail} FAIL", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
