"""Capacités effectives du contrôleur (contrainte b).

capacités EFFECTIVES = min(capacités contrôleur, plafonds agent du serveur).

Sources lues (jamais codées en dur) :
  - contrôleur : configs/<contrôleur>.yaml (clé max_cmd) + bornes du contrat
    (fastsac_lane.CMD_MIN/CMD_MAX, lisées au module, elles-mêmes sources du
    téléop_min) ;
  - serveur : reconstruction/docker/compose.yaml, variables TELEOP_AGENT_MAX
    (vx, vy, wz), lues en texte — ce fichier est lu, jamais modifié.

Un contrôleur est déclaré dans controller_capabilities.yaml (engagé) ;
load_capabilities() recalcule et VÉRIFIE que le YAML est à jour.
"""

import os

import yaml

DEPLOY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(DEPLOY_DIR, "..", ".."))
CAPABILITIES_YAML = os.path.join(os.path.dirname(__file__), "controller_capabilities.yaml")
COMPOSE_PATH = os.path.join(REPO_ROOT, "reconstruction", "docker", "compose.yaml")

# Ordre des axes : [vx, vy, wz] (m/s, m/s, rad/s) — contrat des deux lanes.
AXES = ("vx", "vy", "wz")


def _controller_bounds(controller: str) -> dict:
    """Bornes du contrat contrôleur : intersection yaml (max_cmd) et code."""
    from fastsac_lane import CMD_MIN, CMD_MAX  # vx [0, 0.5], vy ±0.4, wz ±0.8

    cfg_path = os.path.join(DEPLOY_DIR, "configs", f"{controller}.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    max_cmd = [float(v) for v in cfg["max_cmd"]]
    return {
        # min : max(CMD_MIN, -max_cmd) — le yaml ne donne que max_cmd, symétrique
        # pour vy/wz ; vx garde sa borne basse du contrat (0 : pas de recul).
        "min": [max(float(CMD_MIN[i]), -max_cmd[i]) for i in range(3)],
        "max": [min(float(CMD_MAX[i]), max_cmd[i]) for i in range(3)],
    }


def _server_agent_max(compose_path: str = COMPOSE_PATH) -> list:
    """TELEOP_AGENT_MAX du compose du serveur (texte 'vx,vy,wz')."""
    with open(compose_path) as f:
        compose = yaml.safe_load(f)
    env = compose["services"]["teleop"]["environment"]
    envd = {}
    for item in env:
        k, _, v = item.partition("=")
        envd[k] = v
    return [float(x) for x in envd["TELEOP_AGENT_MAX"].split(",")]


def compute_effective(controller: str = "fastsac_43dof") -> dict:
    """Capacités effectives = min(contrôleur, plafonds agent), par axe."""
    ctrl = _controller_bounds(controller)
    agent = _server_agent_max()
    return {
        "controller": controller,
        "controller_min": ctrl["min"],
        "controller_max": ctrl["max"],
        "server_agent_max": agent,
        "effective_min": [
            max(ctrl["min"][i], -agent[i]) for i in range(3)
        ],
        "effective_max": [
            min(ctrl["max"][i], agent[i]) for i in range(3)
        ],
    }


def load_capabilities(controller: str = "fastsac_43dof") -> dict:
    """Capacités du YAML engagé, VÉRIFIÉES contre les sources. Lève si divergent."""
    with open(CAPABILITIES_YAML) as f:
        caps = yaml.safe_load(f)
    if caps["controller"] != controller:
        raise ValueError(
            f"controller_capabilities.yaml décrit '{caps['controller']}', "
            f"pas '{controller}'"
        )
    live = compute_effective(controller)
    for key in ("effective_min", "effective_max"):
        if [round(v, 6) for v in caps[key]] != [round(v, 6) for v in live[key]]:
            raise ValueError(
                f"controller_capabilities.yaml périmé ({key}: {caps[key]} vs "
                f"{live[key]}). Sources changées (yaml contrôleur ou plafonds "
                "TELEOP_AGENT_MAX du compose) : régénérer le YAML."
            )
    return caps


def validate_cmd(cmd, caps: dict) -> tuple[bool, str]:
    """Une commande (vx, vy, wz) est-elle dans les capacités effectives ?"""
    vx, vy, wz = (float(c) for c in cmd[:3])
    for i, val in enumerate((vx, vy, wz)):
        lo, hi = caps["effective_min"][i], caps["effective_max"][i]
        if not (lo - 1e-9 <= val <= hi + 1e-9):
            axis = AXES[i]
            return False, (
                f"{axis}={val:+.3f} hors capacités effectives "
                f"[{lo:+.3f}, {hi:+.3f}] "
                f"(contrôleur [{caps['controller_min'][i]:+.3f}, "
                f"{caps['controller_max'][i]:+.3f}], plafond serveur "
                f"{caps['server_agent_max'][i]:+.3f})"
            )
    return True, ""
