"""Test headless de dev/sim_garde_live.py : run scripté 5 s, pas de chute, bilan produit."""
import os

from dev.sim_garde_live import run


def test_sim_garde_live_5s_sans_chute(tmp_path):
    bilan = run(vmax=10.0, pad="script", script="5:0.3,0,0", duration=5.0,
                view=False, log_dir=str(tmp_path))
    assert bilan["fallen"] is False
    assert bilan["ticks"] > 2000
    assert bilan["arrets_garde_emule"] == []
    assert os.listdir(tmp_path), "bilan JSON non sauvegardé"
