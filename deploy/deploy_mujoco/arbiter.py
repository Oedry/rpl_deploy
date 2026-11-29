import mujoco
import numpy as np


# Posture par défaut des 8 articulations épaules/coudes pendant la manipulation
# (utilisée tant qu'aucune cible webcam n'est reçue ou en fallback sans ROS)
ARM_MANIP_POSE: dict[str, float] = {
    "left_shoulder_pitch_joint": -0.30,
    "left_shoulder_roll_joint": 0.18,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.65,
    "right_shoulder_pitch_joint": -0.30,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.65,
}

# En mode manipulation, le bassin reste droit grâce au MASQUE des bras dans l'obs de
# la policy (RplLane.mask_arms_obs, voir rpl_lane.py) — pas de compensation waist, qui
# entrerait en conflit avec la policy (testé : instable).


class JointArbiter:
    """
    Centralise et fusionne à 50 Hz les consignes articulaires sans overlap entre :
      - Locomotion RL (29 DDL corps + balancier bras/poignets quand B est OFF)
      - Bras IA Webcam (8 DDL épaules/coudes uniquement quand B est ON)
      - Mains Leap Motion (6 DDL poignets + 14 DDL doigts Dex3-1 uniquement quand B est ON)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        default_angles: np.ndarray,
        body_joint_names: list[str],
        lock_arms_for_manip: bool = True,
    ):
        self.model = model
        self.ndof = len(default_angles)
        self.body_joint_names = list(body_joint_names)
        self.lock_arms_for_manip = lock_arms_for_manip

        self.body_target = default_angles.copy().astype(np.float32)

        # Indexation stricte des 8 articulations épaules/coudes dans body_target
        self.arm_targets: dict[str, float] = dict(ARM_MANIP_POSE)
        self.arm_index_by_name: dict[str, tuple[int, int]] = {}
        self.arm_indices: list[tuple[int, float]] = []
        for jname, target_val in ARM_MANIP_POSE.items():
            if jname in self.body_joint_names:
                idx_in_body = self.body_joint_names.index(jname)
                jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                self.arm_index_by_name[jname] = (idx_in_body, jnt_id)
                self.arm_indices.append((idx_in_body, target_val))

        # Indexation stricte des 6 axes de poignets dans body_target
        self.wrist_indices: dict[str, list[tuple[int, int, int]]] = {}
        for side in ("left", "right"):
            self.wrist_indices[side] = []
            for axis_idx, suffix in enumerate(("wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint")):
                jname = f"{side}_{suffix}"
                jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jname in self.body_joint_names and jnt_id >= 0:
                    idx_in_body = self.body_joint_names.index(jname)
                    self.wrist_indices[side].append((axis_idx, idx_in_body, jnt_id))

        # Consignes des 14 articulations des mains Dex3-1 (*_hand_*)
        self.hand_targets: dict[str, float] = {}
        for j in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if "_hand_" in jname:
                self.hand_targets[jname] = 0.0

        # Index des 3 DDL de taille (waist yaw=0, roll=1, pitch=2) dans body_target
        self.waist_indices: dict[int, int] = {}
        for axis, suffix in enumerate(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")):
            if suffix in self.body_joint_names:
                self.waist_indices[axis] = self.body_joint_names.index(suffix)

    def update_locomotion(self, target_dof_pos: np.ndarray) -> None:
        self.body_target[:] = target_dof_pos
        if self.lock_arms_for_manip:
            for jname, (idx_in_body, _) in self.arm_index_by_name.items():
                self.body_target[idx_in_body] = self.arm_targets[jname]

    def update_arms(self, arm_targets: dict[str, float] | None = None) -> None:
        """Applique uniquement les 8 DDL épaules/coudes en mode manipulation (B ON)."""
        if not self.lock_arms_for_manip:
            return
        if arm_targets:
            for jname, val in arm_targets.items():
                entry = self.arm_index_by_name.get(jname)
                if entry is not None:
                    idx_in_body, jnt_id = entry
                    v = float(val)
                    if jnt_id >= 0:
                        low, high = self.model.jnt_range[jnt_id]
                        if low < high:
                            v = float(np.clip(v, low, high))
                    self.arm_targets[jname] = v
                    self.body_target[idx_in_body] = v

    def update_hands(
        self,
        wrist_overrides: dict[str, list[float]] | None = None,
        finger_targets: dict[str, float] | None = None,
    ) -> None:
        """Applique uniquement les 6 DDL poignets + 14 DDL doigts en mode manipulation (B ON)."""
        if not self.lock_arms_for_manip:
            for jname in self.hand_targets:
                self.hand_targets[jname] = 0.0
            return

        if wrist_overrides:
            for side, rpy in wrist_overrides.items():
                for axis_idx, idx_in_body, jnt_id in self.wrist_indices.get(side, []):
                    low, high = self.model.jnt_range[jnt_id]
                    val = float(rpy[axis_idx])
                    if low < high:
                        val = float(np.clip(val, low, high))
                    self.body_target[idx_in_body] = val

        if finger_targets:
            for jname, val in finger_targets.items():
                if jname in self.hand_targets:
                    self.hand_targets[jname] = float(val)