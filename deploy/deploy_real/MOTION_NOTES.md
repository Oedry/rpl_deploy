# MOTION_NOTES.md — contrat de COMMANDES de la lane motion (motion.pt), lecture seule

CHANGEMENTS (M1.7-P5) : fichier 100 % nouveau. Aucune source modifiée. Toutes les
affirmations citées `fichier:ligne`.

## Politique et obs

- Policy : `deploy/pre_train/g1/motion.pt`, TorchScript — chargée par
  `deploy/deploy_real/deploy_real.py:30` (`torch.jit.load(config.policy_path)`) et
  `deploy/deploy_real/config.py:16` (`policy_path: .../deploy/pre_train/g1/motion.pt`).
- **num_obs = 47**, **num_actions = 12** : `deploy/deploy_real/configs/g1.yaml:39-40`.
  Structure obs (47) : `deploy/deploy_real/deploy_real.py:194-204` :
  `obs[:3] = ang_vel * ang_vel_scale` (gyro IMU, `g1.yaml:33` = 0.25) ;
  `obs[3:6] = get_gravity_orientation(quat)` (`common/rotation_helper.py:5-16`) ;
  `obs[6:9] = cmd * cmd_scale * max_cmd` (`deploy_real.py:201`) ;
  `obs[9:21] = (qj - default_angles) * dof_pos_scale` (12 jambes, `leg_joint2motor_idx`
  = [0..11], `g1.yaml:12`) ; `obs[21:33] = dqj * dof_vel_scale` (0.05) ; `obs[33:45] =
  last_action` ; `obs[45:47] = [sin(2π phase), cos(2π phase)]`, période **0.8 s**
  (`deploy_real.py:190-192, 203-204`).
- Actions = **12 jambes seules** ; taille+bras (17 moteurs) tenus sur
  `arm_waist_target` (zéros) avec gains `arm_waist_kps/kds` — `deploy_real.py:218-226`.

## Contrat de commandes (ce que la policy ACCEPTE en entrée)

- Mapping manette → cmd : `cmd[0] = ly` (vx), `cmd[1] = -lx` (vy), `cmd[2] = -rx` (wz) —
  `deploy_real.py:186-188`.
- Plages normalisées par `max_cmd = [0.8, 0.5, 1.57]` (`g1.yaml:42`) et
  `cmd_scale = [2.0, 2.0, 0.25]` (`g1.yaml:38`) :
  **vx ∈ [-0.8, +0.8] m/s, vy ∈ [-0.5, +0.5] m/s, wz ∈ [-1.57, +1.57] rad/s** envoyables
  à la policy (obs = cmd * cmd_scale * max_cmd).
- **MAIS support réellement entraîné/validé** : `CONTEXT_PAS_DE_COTE.md:§2` — motion.pt
  **chute en stance (~1.6 s) sur les scènes sim 29/43 dof**, latéral OK **uniquement sur
  le XML officiel 12 dof** (`g1_12dof.xml`) → en sim 29/43 dof, ni le stance ni vy ne sont
  validés pour motion. Le test A/B de `test_ab_lanes.py` re-mesure cela.
- ⚠️ Divergence de harness : la branche motion de `run_sim.py:688` fait
  `obs[6:9] = cmd * cmd_scale` (SANS `max_cmd`), alors que le contrat robot réel
  `deploy_real.py:201` et le test `dev/test_lateral_headless.py` (MOTION_MAX_CMD) mettent
  `* max_cmd`. **On suit `deploy_real.py` (contrat officiel robot réel).**

## Gains et pose (différents de homie)

- kps jambes `[100,100,100,150,40,40]*2`, kds `[2,2,2,4,2,2]*2` — `g1.yaml:13-14`
  (identiques aux jambes homie).
- **kps taille+bras `[300,300,300, 100,100,50,50,20,20,20, 100,100,50,50,20,20,20]`, kds
  `[3,3,3, 2,2,2,2,1,1,1, 2,2,2,2,1,1,1]`** — `g1.yaml:22-29` (homie tenait les 17 hauts
  à kp=100/kd=0.5 ; motion les tient plus raide).
- `action_scale = 0.25` (`g1.yaml:37`) ; `default_angles` jambes `[-0.1,0,0,0.3,-0.2,0]*2`
  (`g1.yaml:15-16`) ; `arm_waist_target` = 17 zéros (`g1.yaml:31-35`).
- `control_dt = 0.02` (policy **50 Hz**) — `g1.yaml:2` ; `imu_type: pelvis` (`g1.yaml:4`).
- action → cible : `target_dof_pos = default_angles + action * action_scale` (12 jambes),
  hauts tenus — `deploy_real.py:211, 218-226`.
