#!/usr/bin/env python3
"""test_p6_safety.py — tests de sécurité P6 (gating de capture, gardien
escaliers autonome, sélection de scène).

Exécution (conteneur g1_scan:m2, depuis la racine du dépôt) :
  python3 integration/ros2/test_p6_safety.py

Couverture :
  T1  LocoGate : refus sans aucun loco_state
  T2  LocoGate : refus hors STAND (stand_command=1)
  T3  LocoGate : refus état périmé (âge mural)
  T4  LocoGate : refus attitude / hauteur / gyro hors enveloppe mesurée M5a
  T5  LocoGate : refus appui pied non confirmé (ncon=0 ou force <= 0)
  T6  LocoGate : acceptation avec tous les critères satisfaits
  T7  LocoGate : seuil non caractérisé (null) -> refus
  T8  LocoGate : champ manquant -> refus
  T9  gardien escaliers : plafonnement vx appliqué (logique partagée)
  T10 gardien escaliers : câblage appelé dans _autonomous_tick ET _manual_input_step
  T11 run_sim._verify_scene_selection : scène incompatible (43 DOF vs config 29) refusée
  T12 run_sim._verify_scene_selection : scène générée périmée refusée
  T13 scan.yaml : seuils de capture_gating présents et caractérisés (non null)
  T14 config : expected_scene_substring présent sur rpl_lane.yaml et 43dof
  T15 ScanManager : gating câblé (constructeur + porte alimentée)
"""

import ast
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "integration", "scanner", "ros_ws", "src", "g1_recon"))
sys.path.insert(0, os.path.join(REPO, "deploy", "deploy_mujoco"))

RESULTS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail and not cond else ""), flush=True)


from g1_recon.loco_gate import LocoGate  # noqa: E402

GATING_CFG = {
    "enabled": True,
    "max_loco_age_s": 1.0,
    "require_stand": True,
    "attitude_rad": {"max_abs_roll": 0.02, "max_abs_pitch": 0.035},
    "pelvis_z_m": {"min": 0.70, "max": 0.79},
    "gyro_rad_s": {"max_abs_wx": 0.25, "max_abs_wy": 0.25, "max_abs_wz": 0.15},
    "require_both_feet_contact": True,
    "history_s": 10.0,
}


def good_state(**overrides) -> dict:
    state = {
        "stand_command": 0.0,
        "stand_forced": False,
        "body_z": 0.7448,
        "roll": 0.003,
        "pitch": 0.010,
        "wx": 0.01,
        "wy": 0.02,
        "wz": 0.01,
        "ncon_L": 2,
        "fz_L": 170.0,
        "ncon_R": 4,
        "fz_R": 170.0,
        "guardian_active": True,
    }
    state.update(overrides)
    return state


def feed_window(gate: LocoGate, span_s: float, state_fn=good_state) -> None:
    """Alimente la porte avec des échantillons couvrant `span_s` (fins incluses)."""
    now = time.monotonic_ns()
    n = 12
    for i in range(n + 1):
        age = span_s * (1.0 - i / n)
        gate.feed(state_fn(), now - int(age * 1e9))


def main() -> int:
    # T1 : aucun échantillon -> refus
    gate = LocoGate(GATING_CFG)
    ok, reasons = gate.evaluate_recent(0.5)
    check("T1 refus sans loco_state", not ok and any("no loco_state" in r for r in reasons), str(reasons))

    # T2 : hors STAND -> refus
    gate = LocoGate(GATING_CFG)
    feed_window(gate, 0.6, lambda: good_state(stand_command=1.0))
    ok, reasons = gate.evaluate_recent(0.5)
    check("T2 refus hors STAND (stand_command=1)", not ok and any("not STAND" in r for r in reasons), str(reasons))

    # T3 : état périmé -> refus
    gate = LocoGate(GATING_CFG)
    gate.feed(good_state(), time.monotonic_ns() - int(3.0 * 1e9))
    ok, reasons = gate.evaluate_recent(0.5)
    check("T3 refus loco_state périmé (3 s > 1 s)", not ok and any("stale" in r for r in reasons), str(reasons))

    # T4 : attitude / hauteur / gyro hors enveloppe -> refus
    for field, value, tag in (
        ("roll", 0.05, "roll"),
        ("pitch", 0.08, "pitch"),
        ("body_z", 0.65, "hauteur basse"),
        ("body_z", 0.85, "hauteur haute"),
        ("wx", 0.5, "wx"),
        ("wy", 0.5, "wy"),
        ("wz", 0.4, "wz"),
    ):
        gate = LocoGate(GATING_CFG)
        feed_window(gate, 0.6, lambda f=field, v=value: good_state(**{f: v}))
        ok, reasons = gate.evaluate_recent(0.5)
        check(f"T4 refus {tag} hors tolérance mesurée", not ok, str(reasons[:2]))

    # T5 : appuis non confirmés -> refus
    for kwargs, tag in (
        (dict(ncon_L=0), "pied gauche sans contact"),
        (dict(fz_R=0.0), "pied droit force nulle"),
        (dict(ncon_L=2, fz_L=0.0), "contact sans force"),
    ):
        gate = LocoGate(GATING_CFG)
        feed_window(gate, 0.6, lambda kw=kwargs: good_state(**kw))
        ok, reasons = gate.evaluate_recent(0.5)
        check(f"T5 refus appui invalide ({tag})", not ok and any("contact" in r for r in reasons), str(reasons[:2]))

    # T6 : tous critères satisfaits -> acceptation
    gate = LocoGate(GATING_CFG)
    feed_window(gate, 0.6)
    ok, reasons = gate.evaluate_recent(0.5)
    check("T6 acceptation critères complets", ok, str(reasons))

    # T7 : seuil non caractérisé -> refus
    cfg = {**GATING_CFG, "attitude_rad": {"max_abs_roll": None, "max_abs_pitch": 0.035}}
    gate = LocoGate(cfg)
    feed_window(gate, 0.6)
    ok, reasons = gate.evaluate_recent(0.5)
    check("T7 refus seuil non caractérisé (roll null)", not ok and any("uncharacterized" in r for r in reasons), str(reasons[:2]))

    # T8 : champ manquant -> refus
    gate = LocoGate(GATING_CFG)
    feed_window(gate, 0.6, lambda: {k: v for k, v in good_state().items() if k != "fz_L"})
    ok, reasons = gate.evaluate_recent(0.5)
    check("T8 refus champ manquant (fz_L)", not ok and any("missing field" in r for r in reasons), str(reasons[:2]))

    # T9 : plafonnement gardien (logique partagée)
    from controllers.locomotion import LocomotionController  # noqa: E402

    import numpy as np  # noqa: E402

    loco = LocomotionController.__new__(LocomotionController)
    loco.escalier_actif = True
    loco.gardien_mode = "normal"
    loco.gardien_outrepasse = False
    loco.cap_vx = 0.30
    loco.episode_cap_printed = False
    loco.target_cmd = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    loco._apply_guardian_cap()
    check("T9 gardien: vx plafonné en zone escalier", abs(float(loco.target_cmd[0]) - 0.30) < 1e-6, str(loco.target_cmd))

    loco.escalier_actif = False
    loco.target_cmd = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    loco._apply_guardian_cap()
    check("T9 gardien: vx inchangé hors zone escalier", abs(float(loco.target_cmd[0]) - 0.8) < 1e-6, str(loco.target_cmd))

    loco.gardien_outrepasse = True
    loco.escalier_actif = True
    loco.target_cmd = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    loco._apply_guardian_cap()
    check("T9 gardien: outrepasse respecté", abs(float(loco.target_cmd[0]) - 0.8) < 1e-6, str(loco.target_cmd))

    # T10 : câblage structural — _apply_guardian_cap appelé dans les deux chemins
    src = open(os.path.join(REPO, "deploy", "deploy_mujoco", "controllers", "locomotion.py")).read()
    tree = ast.parse(src)
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("_autonomous_tick", "_manual_input_step"):
            calls[node.name] = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "_apply_guardian_cap"
                for n in ast.walk(node)
            )
    check("T10 gardien câblé dans _autonomous_tick", calls.get("_autonomous_tick") is True, str(calls))
    check("T10 gardien câblé dans _manual_input_step", calls.get("_manual_input_step") is True, str(calls))

    # T11/T12 : gardes de scène run_sim
    import run_sim  # noqa: E402

    model = SimpleNamespace(njnt=30, nu=35, nq=36)
    cfg29 = {"expected_scene_substring": "29dof"}
    import tempfile  # noqa: E402

    with tempfile.TemporaryDirectory() as tmp_ok:
        gen_ok = Path(tmp_ok) / "integration" / "mujoco" / "generated"
        gen_ok.mkdir(parents=True)
        fresh = gen_ok / "rpl_terrain_29dof_m3.xml"
        fresh.write_text("<mujoco/>")
        try:
            run_sim._verify_scene_selection(str(fresh), cfg29, model)
            check("T11 scène 29 DOF conforme acceptée", True)
        except SystemExit as exc:
            check("T11 scène 29 DOF conforme acceptée", False, str(exc))
    try:
        run_sim._verify_scene_selection(
            "/tmp/integration/mujoco/generated/rico_scene_g1_43dof_static.xml", cfg29, model
        )
        check("T11 scène 43 DOF refusée avec config 29", False, "aucun refus")
    except SystemExit as exc:
        check("T11 scène 43 DOF refusée avec config 29", "REFUS" in str(exc), str(exc))

    with tempfile.TemporaryDirectory() as tmp:
        gen = Path(tmp) / "integration" / "mujoco" / "generated"
        gen.mkdir(parents=True)
        stale = gen / "rpl_terrain_29dof_m3.xml"
        stale.write_text("<mujoco/>")
        old = time.time() - 3600.0
        os.utime(stale, (old, old))
        canonical = Path(tmp) / "rpl_terrain_29dof.xml"
        canonical.write_text("<mujoco/>")
        run_sim.CANONICAL_SCENE = str(canonical)
        run_sim.CANONICAL_ROBOT = str(canonical)
        try:
            run_sim._verify_scene_selection(str(stale), cfg29, model)
            check("T12 scène générée périmée refusée", False, "aucun refus")
        except SystemExit as exc:
            check("T12 scène générée périmée refusée", "périmée" in str(exc), str(exc))
        os.utime(stale, None)
        try:
            run_sim._verify_scene_selection(str(stale), cfg29, model)
            check("T12 scène générée fraîche acceptée", True)
        except SystemExit as exc:
            check("T12 scène générée fraîche acceptée", False, str(exc))

    # T13 : seuils de capture_gating caractérisés (non null)
    import yaml  # noqa: E402

    scan_cfg = yaml.safe_load(
        (Path(REPO) / "integration" / "scanner" / "config" / "scan.yaml").read_text()
    )
    gating = scan_cfg.get("capture_gating", {})
    required = [
        ("attitude_rad", "max_abs_roll"),
        ("attitude_rad", "max_abs_pitch"),
        ("pelvis_z_m", "min"),
        ("pelvis_z_m", "max"),
        ("gyro_rad_s", "max_abs_wx"),
        ("gyro_rad_s", "max_abs_wy"),
        ("gyro_rad_s", "max_abs_wz"),
    ]
    missing = [
        f"{sec}.{key}" for sec, key in required
        if gating.get(sec, {}).get(key) is None
    ]
    check("T13 seuils capture_gating tous caractérisés", gating.get("enabled") is True and not missing, str(missing))

    # T14 : expected_scene_substring présent sur les deux configs
    for name, expected in (("rpl_lane.yaml", "29dof"), ("rpl_lane_43dof.yaml", "43dof")):
        cfg = yaml.safe_load(
            (Path(REPO) / "deploy" / "deploy_mujoco" / "configs" / name).read_text()
        )
        check(f"T14 {name}: expected_scene_substring='{expected}'",
              cfg.get("expected_scene_substring") == expected, str(cfg.get("expected_scene_substring")))

    # T15 : ScanManager — gating câblé au constructeur
    try:
        os.environ.setdefault("G1_SCANNER_ROOT", os.path.join(REPO, "integration", "scanner"))
        import rclpy  # noqa: E402
        from g1_recon.scan_manager import ScanManager  # noqa: E402

        rclpy.init()
        node = ScanManager()
        check("T15 ScanManager: porte active", node.loco_gate.enabled)
        node.loco_gate.feed(good_state(stand_command=1.0), time.monotonic_ns())
        ok, reasons = node.loco_gate.evaluate_recent(0.5)
        check("T15 ScanManager: refus via porte câblée (hors STAND)", not ok and any("not STAND" in r for r in reasons), str(reasons[:2]))
        node.destroy_node()
        rclpy.shutdown()
    except Exception as exc:  # environnement sans rclpy/interfaces : test ignoré, signalé
        check("T15 ScanManager: gating câblé (construction node)", False, f"skip/env: {exc!r}")

    n_fail = sum(1 for _, ok_, _ in RESULTS if not ok_)
    print(f"\n[SUMMARY] {len(RESULTS) - n_fail}/{len(RESULTS)} PASS, {n_fail} FAIL", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
