import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "g1_recon"
SCANNER_ROOT = ROOT.parents[2]


def _method(source, class_name, method_name):
    tree = ast.parse(source)
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == method_name)


def _contains_gt_debug(node):
    return any(
        isinstance(child, ast.Name) and child.id == "gt_debug"
        or isinstance(child, ast.Attribute) and child.attr == "gt_debug"
        for child in ast.walk(node)
    )


def _calls(node, name):
    return [
        child for child in ast.walk(node)
        if isinstance(child, ast.Call)
        and ((isinstance(child.func, ast.Name) and child.func.id == name)
             or (isinstance(child.func, ast.Attribute)
                 and child.func.attr == name))
    ]


def test_gt_debug_configuration_is_off_by_default():
    for path in (SCANNER_ROOT / "config" / "scan.yaml",
                 SCANNER_ROOT / "config" / "operator_ui.yaml"):
        assert "gt_debug: false" in path.read_text()


def test_camera_click_and_object_goal_do_not_use_default_scene_data():
    ui_source = (PACKAGE / "operator_ui.py").read_text()
    click = _method(ui_source, "OperatorUI", "handle_click")
    click_text = ast.get_source_segment(ui_source, click)
    assert "click_point_from_depth" in click_text
    assert "scene_registry" not in click_text
    assert "ground_truth" not in click_text
    assert "gt_debug=false" in click_text

    scan_source = (PACKAGE / "scan_manager.py").read_text()
    scan = _method(scan_source, "ScanManager", "_execute_scan")
    nav_calls = _calls(scan, "nav_obstacles")
    assert len(nav_calls) == 1
    assert any(
        isinstance(node, ast.If)
        and _contains_gt_debug(node.test)
        and any(call in ast.walk(node) for call in nav_calls)
        for node in ast.walk(scan)
    )
    # Le message de refus est réparti sur deux littéraux sources adjacents :
    # remplacer les guillemets par des espaces PUIS normaliser les blancs,
    # sinon les tokens « " » isolés laissent un double espace.
    scan_text = " ".join(
        ast.get_source_segment(scan_source, scan).replace('"', " ").split())
    assert "live RGB-D occupancy grid is not connected" in scan_text


def test_gt_scene_helpers_require_explicit_opt_in():
    from g1_recon.environment_map import scene_objects
    from g1_recon.v3_nav import nav_obstacles, scene_ground_truth
    from g1_recon.zone_follow import obstacle_provider

    with pytest.raises(RuntimeError, match="gt_debug=false"):
        scene_objects()
    with pytest.raises(RuntimeError, match="gt_debug=false"):
        scene_ground_truth()
    with pytest.raises(RuntimeError, match="gt_debug=false"):
        obstacle_provider()
    with pytest.raises(RuntimeError, match="gt_debug=false"):
        nav_obstacles((0.0, 0.0), 0.2)
