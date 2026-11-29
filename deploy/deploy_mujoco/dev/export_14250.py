#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# export_14250.py — exporte le checkpoint rsl_rl/Isaac Lab model_14250.pt
# (run g1_agile_flat) en TorchScript déterministe (sortie MEAN de l'acteur)
# pour le deploy MuJoCo : deploy/pre_train/g1/model_14250_jit.pt
#
# Contrat (depuis params/agent.yaml + params/env.yaml du checkpoint) :
#   actor = MLPModel hidden_dims [256, 256, 128], activation ELU,
#   obs_normalization: false, distribution gaussienne (on exporte la MEAN,
#   pas l'échantillon) ; action = joint_pos scale 0.25, use_default_offset.
# Lancement (venv ~/unitree_env) :
#   cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
#   python3 export_14250.py
# ---------------------------------------------------------------------------
import os
import sys

import torch
import yaml

CKPT_DIR = os.path.expanduser("~/Downloads/collegue_hackathon/checkpoints")
CKPT_PATH = os.path.join(CKPT_DIR, "model_14250.pt")
AGENT_YAML = os.path.join(CKPT_DIR, "params", "agent.yaml")
OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "pre_train", "g1", "model_14250_jit.pt"
)

EXPECTED_OBS = 48
EXPECTED_ACTIONS = 12


def main():
    # dims depuis agent.yaml (source de vérité)
    with open(AGENT_YAML, "r") as f:
        agent = yaml.load(f, Loader=yaml.FullLoader)
    hidden = agent["actor"]["hidden_dims"]
    activation = agent["actor"]["activation"]
    assert agent["actor"]["obs_normalization"] is False, "obs_normalization doit être false (obs brutes)"
    print(f"[EXPORT] actor: hidden_dims={hidden} activation={activation} obs_normalization=false")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    print(f"[EXPORT] clés top du checkpoint : {list(ckpt.keys())}")
    sd = ckpt["actor_state_dict"]  # Isaac Lab rsl_rl : actor_state_dict avec mlp.*
    print("[EXPORT] clés actor_state_dict :")
    for k, v in sd.items():
        print(f"    {k}: {tuple(v.shape) if hasattr(v, 'shape') else v}")

    # shapes réelles du checkpoint AVANT toute reconstruction (contrat : obs=48, actions=12)
    in_shape = sd["mlp.0.weight"].shape[1]
    out_shape = sd[f"mlp.{2 * len(hidden)}.weight"].shape[0]
    print(f"[EXPORT] shapes MLP du checkpoint : entrée obs = {in_shape}, sortie actions = {out_shape}")
    if in_shape != EXPECTED_OBS or out_shape != EXPECTED_ACTIONS:
        sys.exit(f"[EXPORT] ÉCHEC contrat : le checkpoint attend obs={in_shape} (contrat {EXPECTED_OBS}), "
                 f"actions={out_shape} (contrat {EXPECTED_ACTIONS}) — aucun jit produit. "
                 f"Vérifier le bon checkpoint ou le vrai layout d'obs (98 = 48 + 50 ? ex. height_scan 50 points).")

    # reconstruction du MLP exact : Linear+ELU ... Linear ; la MEAN = sortie du MLP
    dims = [EXPECTED_OBS] + list(hidden) + [EXPECTED_ACTIONS]
    layers = []
    for i in range(len(dims) - 1):
        layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(torch.nn.ELU())
    mlp = torch.nn.Sequential(*layers)

    # chargement en dur avec assert de shapes (on strippe le préfixe 'mlp.' -> clés du Sequential)
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("mlp."):
            new_sd[k[len("mlp."):]] = v
        # 'distribution.std_param' ignoré : on exporte la MEAN déterministe
    for k, v in new_sd.items():
        assert k in mlp.state_dict(), f"clé inattendue {k}"
        assert mlp.state_dict()[k].shape == v.shape, f"shape mismatch {k}: {mlp.state_dict()[k].shape} vs {v.shape}"
    mlp.load_state_dict(new_sd, strict=True)

    class ActorMean(torch.nn.Module):
        """Sortie MEAN déterministe de l'acteur (pas d'échantillon gaussien)."""
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp

        def forward(self, obs):
            return self.mlp(obs)

    actor = ActorMean(mlp)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)

    # sanity : déterministe (2 appels identiques)
    with torch.no_grad():
        x = torch.zeros(1, EXPECTED_OBS)
        y1 = actor(x)
        y2 = actor(x)
    assert torch.equal(y1, y2), "l'export doit être déterministe (mean)"
    print(f"[EXPORT] sanity déterministe OK, sortie @obs=0: shape {tuple(y1.shape)}")

    scripted = torch.jit.script(actor)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    scripted.save(OUT_PATH)
    print(f"[EXPORT] TorchScript sauvegardé : {OUT_PATH} ({os.path.getsize(OUT_PATH)} octets)")
    # rechargement pour vérifier
    loaded = torch.jit.load(OUT_PATH)
    with torch.no_grad():
        y3 = loaded(x)
    assert torch.allclose(y1, y3), "le jit rechargé doit donner la même sortie"
    print("[EXPORT] reload jit OK, sortie identique. TERMINE.")


if __name__ == "__main__":
    main()
