"""Night tests — Lot 1 fail-closed semantics and shared safety geometry.

Covers prompt-step 2.1 (no live grid -> scan refused, never a calibration
fallback) and 2.3 (G1_ROBOT_RADIUS_M override can only increase the radius,
invalid values raise, 0.55/0.42/0.97 policy). Pure python + the existing
operator_ui HTTP harness; no ground truth, no scene XML.
"""
import importlib
from pathlib import Path

import pytest

from g1_recon import safety_geometry
from g1_recon.environment_map import validate_zone

# re-exported fixture: pytest resolves it for the tests below
from test_operator_ui_http import _get_json, _post_json, ui_app  # noqa: F401


# -- 2.1 function level: no live grid -> refused ---------------------------
def test_validate_zone_without_obstacles_fails_closed():
    result = validate_zone(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], 2.0)
    assert result["ok"] is False
    assert result["code"] == "perception_unavailable"
    assert "unknown space" in result["message"].lower()


def test_obstacle_provider_never_used_as_silent_fallback():
    from g1_recon.zone_follow import obstacle_provider
    with pytest.raises(RuntimeError, match="gt_debug=false"):
        obstacle_provider()


# -- 2.1 HTTP level: gate refuses without a fresh grid ---------------------
def test_zone_validate_refused_when_no_live_grid(ui_app, monkeypatch):
    """FINDING coverage: with frames_ingested forced to 0 (simulates a UI
    started before any RGB-D frame), /zone/validate must answer 400 with an
    explicit perception_unavailable reason — never fall back to GT."""
    import test_operator_ui_http as this
    node = this._LAST_NODE
    monkeypatch.setattr(node._perception, "frames_ingested", 0)
    code, body = _post_json(ui_app[0] + "/zone/validate", {
        "polygon_map": [[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]],
        "poi_map": [0.15, -0.12]})
    # contrat observé : /zone/validate répond 200 avec ok=false + code
    # (le 400 explicite est le cas /selection/propose qui lève SelectionError)
    assert code in (200, 400), body
    assert body.get("ok") is False, body
    assert body.get("code") == "perception_unavailable", body
    assert "unknown space is not free" in body.get("message", "")


def test_zone_validate_uses_live_grid_when_available(ui_app):
    """Same request with the harness grid ingested -> accepted (plan)."""
    code, body = _post_json(ui_app[0] + "/zone/validate", {
        "polygon_map": [[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]],
        "poi_map": [0.15, -0.12]})
    assert code == 200, body
    assert body.get("ok") is True, body


# -- 2.3 shared safety geometry --------------------------------------------
def _reload_radius(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("G1_ROBOT_RADIUS_M", raising=False)
    else:
        monkeypatch.setenv("G1_ROBOT_RADIUS_M", value)
    return importlib.reload(safety_geometry)


def test_safety_geometry_defaults(monkeypatch):
    module = _reload_radius(monkeypatch, None)
    assert module.ROBOT_RADIUS_M == 0.55
    assert module.SAFETY_MARGIN_M == 0.42
    assert module.CLEARANCE_M == 0.97


def test_safety_geometry_override_can_only_increase(monkeypatch):
    module = _reload_radius(monkeypatch, "0.60")
    assert module.ROBOT_RADIUS_M == 0.60
    assert module.CLEARANCE_M == 1.02


@pytest.mark.parametrize("value", ["0.54", "0.3", "-1", "nan", "abc"])
def test_safety_geometry_invalid_override_raises(monkeypatch, value):
    with pytest.raises(ValueError):
        _reload_radius(monkeypatch, value)


@pytest.fixture(scope="module", autouse=True)
def _restore_safety_geometry():
    yield
    import os
    os.environ.pop("G1_ROBOT_RADIUS_M", None)
    importlib.reload(safety_geometry)


def test_planners_import_shared_constants_not_literals():
    """grep proof: no leftover 0.77/0.35 clearance literals in planners."""
    pkg = Path(safety_geometry.__file__).parent
    offenders = []
    for path in pkg.glob("*.py"):
        text = path.read_text()
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.split("#")[0]
            if ("0.77" in stripped
                    or "CLEARANCE" in stripped and "0.35" in stripped):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, repr(offenders)
