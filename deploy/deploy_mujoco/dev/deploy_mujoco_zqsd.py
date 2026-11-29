# Fork de deploy_mujoco.py (unitree_rl_gym) : cmd pilotee au clavier.
# Codes GLFW = touches PHYSIQUES (independant du layout AZERTY) :
#   Z avant / S arriere / Q-D gauche-droite / flesches rotation / R stop
# Semantique par PALIERS (+-0.25 a chaque pression, bornes max_cmd officielles).
import argparse, os, sys, time
import mujoco, mujoco.viewer
import numpy as np
import torch
import yaml

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _p in (_DEPLOY, os.path.abspath(os.path.join(_DEPLOY, "..", ".."))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from legged_gym import LEGGED_GYM_ROOT_DIR

KEY_W, KEY_A, KEY_S, KEY_D = 87, 65, 83, 68
KEY_LEFT, KEY_RIGHT, KEY_R = 263, 262, 82

def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion[0], quaternion[1], quaternion[2], quaternion[3]
    g = np.zeros(3)
    g[0] = 2 * (-qz * qx + qw * qy)
    g[1] = -2 * (qz * qy + qw * qx)
    g[2] = 1 - 2 * (qw * qw + qz * qz)
    return g

def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q) * kp + (target_dq - dq) * kd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, nargs="?", default="g1_terrain.yaml")
    args = parser.parse_args()
    with open(f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_mujoco/configs/{args.config_file}") as f:
        config = yaml.safe_load(f)
        policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]
        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)
        default_angles = np.array(config["default_angles"], dtype=np.float32)
        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)
        num_actions = config["num_actions"]
        num_obs = config["num_obs"]
        max_cmd = np.array(config["max_cmd"], dtype=np.float32)

    cmd = np.zeros(3, dtype=np.float32)
    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)
    INC = np.array([0.25, 0.25, 0.5], dtype=np.float32)

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt
    policy = torch.jit.load(policy_path)

    def key_callback(keycode):
        if keycode == KEY_W: cmd[0] = min(cmd[0] + INC[0], max_cmd[0])
        elif keycode == KEY_S: cmd[0] = max(cmd[0] - INC[0], -max_cmd[0])
        elif keycode == KEY_A: cmd[1] = min(cmd[1] + INC[1], max_cmd[1])
        elif keycode == KEY_D: cmd[1] = max(cmd[1] - INC[1], -max_cmd[1])
        elif keycode == KEY_LEFT: cmd[2] = min(cmd[2] + INC[2], max_cmd[2])
        elif keycode == KEY_RIGHT: cmd[2] = max(cmd[2] - INC[2], -max_cmd[2])
        elif keycode == KEY_R: cmd[:] = 0.0
        print(f"cmd: vx={cmd[0]:+.2f}  vy={cmd[1]:+.2f}  wz={cmd[2]:+.2f}")

    print("[teleop] fenetre MuJoCo (cliquer dessus) :")
    print("  Z=avant(+0.25)  S=arriere  Q/D=lateral  fleches=rotation  R=stop")
    print("  Si Q/D inversent le sens : echanger les signes KEY_A/KEY_D ci-dessus.")

    counter = 0
    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as viewer:
        while viewer.is_running():
            step_start = time.time()
            tau = pd_control(target_dof_pos, d.qpos[7:], kps, np.zeros_like(kds), d.qvel[6:], kds)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            counter += 1
            if counter % control_decimation == 0:
                qj = (d.qpos[7:] - default_angles) * dof_pos_scale
                dqj = d.qvel[6:] * dof_vel_scale
                gravity_orientation = get_gravity_orientation(d.qpos[3:7])
                omega = d.qvel[3:6] * ang_vel_scale
                period = 0.8
                count = counter * simulation_dt
                phase = count % period / period
                sin_phase = np.sin(2 * np.pi * phase)
                cos_phase = np.cos(2 * np.pi * phase)
                obs[:3] = omega
                obs[3:6] = gravity_orientation
                obs[6:9] = cmd * cmd_scale
                obs[9:9 + num_actions] = qj
                obs[9 + num_actions:9 + 2 * num_actions] = dqj
                obs[9 + 2 * num_actions:9 + 3 * num_actions] = action
                obs[9 + 3 * num_actions:9 + 3 * num_actions + 2] = np.array([sin_phase, cos_phase])
                action = policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
                target_dof_pos = action * action_scale + default_angles
            viewer.sync()
            t = m.opt.timestep - (time.time() - step_start)
            if t > 0:
                time.sleep(t)
