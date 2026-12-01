"""NBV planner pure logic + GT sampling (no ROS, no MuJoCo render)."""

import math
import sys
from pathlib import Path

import numpy as np
import yaml

from g1_recon.nbv_planner import (
    WEIGHT_SETS,
    generate_candidates,
    select_next_view,
    segment_blocked,
)
from g1_recon.safety_geometry import CLEARANCE_M


def test_generate_candidates_respects_clearance():
    obstacles = [(0.79, 0.26, 0.14)]  # near the ring radius 0.78
    cands = generate_candidates((0.0, 0.0), [0.63, 0.78], azimuth_step_deg=30,
                                obstacles=obstacles)
    assert cands
    for c in cands:
        for ox, oy, _ in obstacles:
            assert math.hypot(c.x - ox, c.y - oy) >= CLEARANCE_M - 1e-6


def test_segment_blocked_detects_crossing():
    obstacles = [(0.0, 1.0, 0.10)]
    assert segment_blocked((0.0, 0.0), (0.0, 2.0), obstacles)
    assert not segment_blocked((0.0, 0.0), (2.0, 0.0), obstacles)


def test_select_next_view_picks_gain_and_stops_cleanly():
    gt = np.array([[0.0, 0.0, 0.4], [0.1, 0.0, 0.4], [0.0, 0.1, 0.4]])
    faces = np.zeros(3, dtype=int)
    observed = np.zeros(3, dtype=bool)

    def visibility(cand):
        # candidate at +x sees only the first two points
        return np.array([cand.x > 0, cand.x > 0, False])

    from g1_recon.nbv_planner import Candidate
    cands = [Candidate(x=1.0, y=0.0, yaw=math.pi),
             Candidate(x=-1.0, y=0.0, yaw=0.0)]
    result = select_next_view(cands, observed, gt, visibility,
                              (0.0, 0.0), 0.0,
                              WEIGHT_SETS["balanced"], obstacles=())
    assert result.chosen is not None
    assert result.chosen.gain_fraction > 0
    # everything observed -> stop
    observed[:] = True
    cands = [Candidate(x=1.0, y=0.0, yaw=math.pi)]
    result = select_next_view(cands, observed, gt, visibility,
                              (0.0, 0.0), 0.0, WEIGHT_SETS["balanced"])
    assert result.chosen is None
    assert result.stopped_reason == "below_gain_threshold"


def test_select_next_view_no_candidate():
    from g1_recon.nbv_planner import Candidate
    result = select_next_view([], np.zeros(1, dtype=bool),
                              np.zeros((1, 3)), lambda c: np.zeros(1, bool),
                              (0.0, 0.0), 0.0, WEIGHT_SETS["balanced"])
    assert result.chosen is None
    assert result.stopped_reason == "no_candidate"


def test_sample_target_cylinder_and_box(tmp_path):
    sys.path.insert(0, "/workspace/scripts")
    from nbv_offline import sample_target
    from g1_recon.v3_scenes import build_v3_scene
    xml_path, gt_path = build_v3_scene("n1_socle",
                                       out_dir=tmp_path / "s")
    gt = yaml.safe_load(gt_path.read_text())
    pts, faces, normals = sample_target(gt)
    assert len(pts) > 500
    assert set(np.unique(faces)) == {0, 1, 2}  # side/top/bottom
    assert len(normals) == len(pts)
    # bottom-face normals point down (grazing from above -> never a gain)
    bottom = faces == 2
    assert np.allclose(normals[bottom], [0.0, 0.0, -1.0])
    r = np.hypot(pts[:, 0], pts[:, 1])
    assert r.max() <= 0.061 and abs(r.max() - 0.06) < 1e-6
