"""§11 — ast.literal_eval sur les métadonnées ONNX + bornes de gains (0<kp<300, 0<=kd<20)."""
import os

import numpy as np
import pytest

from policy_fastsac import FastsacPolicy, check_gains

ONNX = os.path.join(os.path.dirname(__file__), "..", "policies", "fastsac_g1_29dof.onnx")


def test_vrai_onnx_charge_et_bornes_ok():
    p = FastsacPolicy(ONNX)   # lit les vraies métadonnées, check_gains inclus
    assert p.kps29.shape == (29,) and p.kds29.shape == (29,)
    assert 0 < p.kps29.min() and p.kps29.max() < 300
    assert 0 <= p.kds29.min() and p.kds29.max() < 20


def test_kp_hors_bornes_refuse():
    with pytest.raises(RuntimeError, match="kp hors bornes"):
        check_gains(np.full(29, 400.0), np.full(29, 2.0))
    with pytest.raises(RuntimeError, match="kp hors bornes"):
        check_gains(np.full(29, 0.0), np.full(29, 2.0))


def test_kd_hors_bornes_refuse():
    with pytest.raises(RuntimeError, match="kd hors bornes"):
        check_gains(np.full(29, 40.0), np.full(29, 25.0))
