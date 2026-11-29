#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# mjlab_stair_policy.py — lane format=="mjlab_stair" du harness deploy_mujoco.
#
# CHANGEMENTS
# [2026-11-24] Création — M2C port stair parkour_mjlab.
#
# Provenance : parkour_mjlab commit 0e2cb60f4af9645ea9fc0a9645ae752129f80645
# (Apache-2.0). Chaque formule est une transcription de leurs modules, citée
# fichier:ligne :
#   - session ONNX + contrat shapes + états récurrents : deploy/stair/sim2sim/policy_runtime.py
#     (INPUT_SHAPES/OUTPUT_SHAPES :194-207, providers CPU :212-222, reset :290-293,
#      __call__/session.run :295-321, _quat_to_rotation :323-347)
#   - prétraitement depth z->tenseur : deploy/stair/sim2sim/sdk2_depth_codec.py:340-367
#     (constantes :23-27)
#   - capture z par pixel (miss, near/far) : deploy/stair/sim2sim/unitree_mujoco_stair_server.py
#     (DepthCamera :733-766, znear=0.001/extent :477, geomgroups 0-2 :742-744)
#   - obs 96 ordre exact : deploy/stair/sim2sim/g1_stair_unitree_mujoco.py:478-497
#   - cible articulaire (appelant) : g1_stair_unitree_mujoco.py:500-508
#   - commande (clip yaw seul) : g1_stair_unitree_mujoco.py:466-475
# Contrat : PORT_CONTRACT.md (même dossier). NE PAS modifier sans mettre à jour PORT_CONTRACT.md.
#
# Ce module n'est importé QUE si format=="mjlab_stair" (import lazy côté appelant),
# donc onnxruntime n'est requis que pour cette lane.
# ---------------------------------------------------------------------------
import math

import numpy as np
import onnxruntime as ort


def quat_to_rotation(qwxyz):
    """Matrice de rotation d'un quaternion wxyz — transcription exacte de
    policy_runtime.py:323-347 (_quat_to_rotation)."""
    quaternion = np.asarray(qwxyz, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError(f"Invalid quaternion: {quaternion}")
    w, x, y, z = quaternion
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), w * w - x * x + y * y - z * z, 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), w * w - x * x - y * y + z * z],
        ],
        dtype=np.float64,
    )


class MjlabStairPolicy:
    """Policy ONNX récurrente "stair" + pipeline depth, contrat parkour_mjlab 0e2cb60f.

    Toutes les constantes viennent du yaml de lane (configs/g1_mjstairs.yaml,
    extrait par import de leurs modules en M2B) — rien n'est codé en dur ici.
    """

    def __init__(self, policy_path, cfg, model=None):
        self.cfg = cfg
        onnx_cfg = cfg["policy_onnx"]
        self.expected_inputs = {k: [int(v) for v in shape] for k, shape in onnx_cfg["inputs"].items()}
        self.expected_outputs = {k: [int(v) for v in shape] for k, shape in onnx_cfg["outputs"].items()}
        # session CPU uniquement — policy_runtime.py:212-222 (providers=["CPUExecutionProvider"])
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(policy_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        # VÉRIFICATION du contrat au chargement (policy_runtime.py:236-253) : noms ET shapes
        actual_in = {i.name: [int(d) for d in i.shape] for i in self.session.get_inputs()}
        actual_out = {o.name: [int(d) for d in o.shape] for o in self.session.get_outputs()}
        if actual_in != self.expected_inputs:
            raise ValueError(f"[MJSTAIR] contrat ONNX entrées rompu : attendu {self.expected_inputs}, "
                             f"reçu {actual_in}")
        if actual_out != self.expected_outputs:
            raise ValueError(f"[MJSTAIR] contrat ONNX sorties rompu : attendu {self.expected_outputs}, "
                             f"reçu {actual_out}")
        self.obs_dim = self.expected_inputs["obs"][1]          # 96 (policy_runtime.py:55)
        self.actions_dim = self.expected_outputs["actions"][1]  # 29 (policy_runtime.py:54)
        self.depth_shape = self.expected_inputs["depth"]        # [1,1,48,64]

        # caméra/depth — toutes les constantes depuis cfg["policy_camera"] (yaml M2B)
        cam = cfg["policy_camera"]
        self.cam_name = cam["name"]                 # "front_depth"
        self.cam_h = int(cam["height"])             # 48
        self.cam_w = int(cam["width"])              # 64
        self.cam_fovy = float(cam["fovy"])          # 58.0
        self.clip_min = float(cam["depth_clip_min"])   # 0.05  (sdk2_depth_codec.py:26)
        self.clip_max = float(cam["depth_clip_max"])   # 3.0   (sdk2_depth_codec.py:27)
        self.miss_val = float(cam["miss_depth_value"]) # 0.05  (codec:364-365)
        self.normalizer = float(cam["normalizer"])     # 3.0   (codec:366)
        self.bg_far_fraction = float(cam["background_far_fraction"])  # 0.99 (server:59)

        # pose par défaut 29 (ordre modèle = ordre joint_names, assert par l'appelant)
        self.default_angles = np.asarray(cfg["default_angles"], dtype=np.float32)
        self.yaw_clip = float(cfg["yaw_clip"])      # 0.8 (g1_stair_unitree_mujoco.py:470-474)

        # modèle (optionnel : test statique sans modèle) — capteurs et options de rendu
        self.model = model
        if model is not None:
            import mujoco
            # gyro du site imu (pelvis) : capteur "imu_gyro" du XML (g1_29dof.xml:521)
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
            if sid < 0:
                raise ValueError("[MJSTAIR] capteur 'imu_gyro' absent du modèle")
            self.gyro_adr = int(model.sensor_adr[sid])
            # options de rendu depth = leur DepthCamera : geomgroups 0-2, ombres/réflexions off
            # (unitree_mujoco_stair_server.py:741-744)
            self.scene_option = mujoco.MjvOption()
            self.scene_option.geomgroup[:] = 0
            self.scene_option.geomgroup[:3] = 1
            # far clip monde (server:747) : zfar * extent ; near posé par l'appelant
            # (m.vis.map.znear = render_near_m / extent, server:477)
            self.far_clip = float(model.vis.map.zfar) * float(model.stat.extent)
        self.reset()

    def reset(self):
        """États récurrents + last_action à zéro — policy_runtime.py:290-293,
        last_action init 0 g1_stair_unitree_mujoco.py:630."""
        self.est_h = np.zeros(self.expected_inputs["estimator_h_in"], dtype=np.float32)
        self.est_c = np.zeros(self.expected_inputs["estimator_c_in"], dtype=np.float32)
        self.rec_h = np.zeros(self.expected_inputs["recurrent_h_in"], dtype=np.float32)
        self.last_action = np.zeros(self.actions_dim, dtype=np.float32)

    def target_to_command(self, cmd):
        """Contrat H : SEUL le yaw est clippé à ±yaw_clip ; cmd_x/cmd_y non clippés —
        transcription de g1_stair_unitree_mujoco.py:466-475 (yaw = clip(cmd_yaw, ±0.8))."""
        cmd = np.asarray(cmd, dtype=np.float32)
        return np.array([cmd[0], cmd[1], float(np.clip(cmd[2], -self.yaw_clip, self.yaw_clip))],
                        dtype=np.float32)

    def build_obs(self, data, cmd):
        """Obs 96 BRUTES, ordre exact du contrat E — g1_stair_unitree_mujoco.py:478-497 :
        [0:3] base_ang_vel = imu_gyro (brut) ; [3:6] projected_gravity = R^T(0,0,-1),
        R du quat pelvis qpos[3:7] wxyz (leur serveur publie imu_quat = framequat site imu
        pelvis, unitree_mujoco_stair_server.py:683) ; [6:9] command BRUT ;
        [9:38] joint_pos - default_angles (ordre modèle) ; [38:67] joint_vel bruts ;
        [67:96] last_action. AUCUNE échelle (normalisation DANS le graphe ONNX)."""
        quat = np.asarray(data.qpos[3:7], dtype=np.float64)          # w,x,y,z (MuJoCo)
        R = quat_to_rotation(quat)                                   # policy_runtime.py:323-347
        projected_gravity = R.T @ np.array([0.0, 0.0, -1.0])          # g1_stair_unitree_mujoco.py:484
        ang_vel = np.asarray(data.sensordata[self.gyro_adr:self.gyro_adr + 3], dtype=np.float32)
        q = np.asarray(data.qpos[7:], dtype=np.float32)
        dq = np.asarray(data.qvel[6:], dtype=np.float32)
        obs = np.concatenate([ang_vel, projected_gravity, np.asarray(cmd, dtype=np.float32),
                              q - self.default_angles, dq, self.last_action]).astype(np.float32)
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"[MJSTAIR] obs shape {obs.shape} != ({self.obs_dim},)")
        return obs

    def render_depth_z(self, renderer, data):
        """Capture le z optique par pixel EXACTEMENT comme leur serveur
        (unitree_mujoco_stair_server.py:748-766) : miss = non fini | z<=0 | z >= 0.99*far -> 0.0.
        Renvoie (z float32 (H,W), fraction de miss)."""
        renderer.update_scene(data, camera=self.cam_name, scene_option=self.scene_option)
        renderer.enable_depth_rendering()     # leur DepthCamera :742 ; idiome harness deploy_mujoco_pad.py:377
        z = np.asarray(renderer.render(), dtype=np.float32)
        renderer.disable_depth_rendering()    # harness :379
        if z.shape != (self.cam_h, self.cam_w):
            raise ValueError(f"[MJSTAIR] depth shape {z.shape} != ({self.cam_h},{self.cam_w})")
        miss = (~np.isfinite(z)) | (z <= 0.0) | (z >= self.far_clip * self.bg_far_fraction)  # :760-764
        z = z.copy()
        z[miss] = 0.0                                                                    # :766
        return np.ascontiguousarray(z, dtype=np.float32), float(miss.mean())

    def preprocess_depth(self, depth_z):
        """Prétraitement EXACT sdk2_depth_codec.py:340-367 : z optique -> rayon euclidien
        -> miss 0.05 -> clip [0.05,3.0] -> /3.0 -> tenseur (1,1,48,64) float32.
        Constantes toutes depuis cfg policy_camera (focal f = 0.5*H/tan(fovy/2), :340-342)."""
        z = np.asarray(depth_z, dtype=np.float32)
        H, W = self.cam_h, self.cam_w
        focal = 0.5 * H / math.tan(0.5 * math.radians(self.cam_fovy))                    # :340-342
        px = (np.arange(W, dtype=np.float32) + 0.5 - 0.5 * W) / focal                    # :343-346
        py = (np.arange(H, dtype=np.float32) + 0.5 - 0.5 * H) / focal                    # :347-348
        scale = np.sqrt(1.0 + py[:, None] ** 2 + px[None, :] ** 2).astype(np.float32)     # :349-352
        ray = z * scale                                                                  # :364
        ray[z == 0.0] = self.miss_val                                                    # :365 (miss -> 0.05)
        out = np.clip(ray, self.clip_min, self.clip_max) / self.normalizer               # :366
        return np.ascontiguousarray(out[None, None, :, :], dtype=np.float32)

    def step(self, obs96, depth_tensor):
        """Un tick policy : run ONNX avec les 5 entrées, récupère actions + 3 états out,
        les stocke pour le tick suivant, met à jour last_action — policy_runtime.py:295-321.
        Renvoie actions (29,) float32. AUCUN clip de l'action (contrat D)."""
        feed = {
            "obs": np.asarray(obs96, dtype=np.float32).reshape(1, self.obs_dim),
            "depth": np.asarray(depth_tensor, dtype=np.float32).reshape(self.depth_shape),
            "estimator_h_in": self.est_h,
            "estimator_c_in": self.est_c,
            "recurrent_h_in": self.rec_h,
        }
        outs = self.session.run(
            ["actions", "estimator_h_out", "estimator_c_out", "recurrent_h_out"], feed)  # :300-312
        names = ["actions", "estimator_h_out", "estimator_c_out", "recurrent_h_out"]
        for name, arr in zip(names, outs):
            arr = np.asarray(arr, dtype=np.float32)
            if list(arr.shape) != self.expected_outputs[name]:
                raise ValueError(f"[MJSTAIR] sortie {name} shape {arr.shape} != {self.expected_outputs[name]}")
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"[MJSTAIR] sortie {name} non finie")
            outs[names.index(name)] = arr
        action, self.est_h, self.est_c, self.rec_h = outs                              # :317-319
        action = action.reshape(self.actions_dim)                                       # :321
        self.last_action[:] = action                                                    # g1_stair_unitree_mujoco.py:645
        return action
