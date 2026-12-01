# Night test journal — 2026, branch dev/3d_reconstruction

Test engineer run, unattended. Prompt: /tmp/night_prompt.md. Rules honored: no branch change, no stash/reset, no edits to deploy/, scripts/, XML, ONNX, m4_cmd_bridge.py, no config value changes.

## Step 0 - Baseline

### 0.1 Branch and status

- `git branch --show-current` -> `dev/3d_reconstruction` (exit 0). Confirmed.
- `git status --short`, `git diff --stat`: 44 modified files, +2351/-506, plus untracked files (see logs/step0_baseline_git.log). Notable untracked: integration/docs/ (7 files), integration/ros2/test_scan_safety_config.py, g1_recon/gt_debug.py, g1_recon/safety_geometry.py, test_gt_execution_gate.py, test_safety_geometry.py, integration/tools/measure_g1_attitude.py, integration/tools/replay_rico_scan_plan.py, scripts/check_g1_scanner_http.py.

### 0.2 HANDOFF_CLAUDE.md read

Conventions noted: integration/ is a directory not a branch; M3 publishes MuJoCo state copies, M4 mailbox only, scan manager owns /scan_object_exec, M5 orchestrator exposes /scan_object; operator grid is a direct RGB-D projection, not the TSDF mesh; scene GT is diagnostic reference only; do not declare the depth fix resolved until points_camera>0 and cells_known>0 observed live; ports 8090; ROS domain 77, CycloneDDS.

### 0.3 Per-file diff summary (integration/ only)

Config:
- integration/config/cyclonedds.xml: NetworkInterface eth0 -> autodetermine=true (Docker bridge/host compat).
- integration/config/integrated_session.yaml: comment update (RICO camera resolution comes from config `camera.resolution`, MJCF lacks it).
- integration/scanner/config/operator_ui.yaml: adds gt_debug:false, camera_tf_tolerance_ns 60ms, perception_grid block (extent 16 m, res 0.05 m, origin camera_start, depth 0.15–8 m, height bands 0.06/1.35 m), default_zone_side_m 1.5.
- integration/scanner/config/recon.yaml: adds tf_timestamp_tolerance_ns 60ms.
- integration/scanner/config/scan.yaml: gt_debug:false added; block_autonomous_without_stair_guardian true->false (comment: RICO flat scene, controller owns locomotion safety).

ROS2:
- integration/ros2/m3_bridge.py: camera selection generalized (d435_color OR head_camera), depth camera may fall back to color camera, resolutions from MJCF or scanner contract config for RICO, d435_mount body falls back to camera body alias, dedicated `_depth_ray_group_for_camera` (head_camera: robot group 0 off, group 3 on) used for depth rays.
- integration/ros2/m5_mission_fsm.py: every transition to ERROR now fills a non-empty `detail` (from reason or default), detail exposed in state payload. (Step 2.6 target.)
- integration/ros2/test_m3_verify.py: RICO 43 DoF support (env G1_SCENE_XML, spawn 32,0,0.78, 43 joints incl. 14 hand joints, relaxed TF tolerances 5 cm, d435 alias check via torso_link).
- integration/ros2/test_m5_fsm.py: new checks 4b — ERROR detail from reason and from force_state.

g1_recon package:
- console_page.py: scan-outcome banner (en cours/réussi/abandonné) rendered from last_scan_result or POST response; UI JS no longer prints "started" without checking error (scanOutcomeFromResponse maps missing/failed responses to abandonné); world2scr/scr2world now use clientWidth/Height (DPR fix); robot heading drawn from robot_heading_xy; safetyClearanceSummary uses map.robot_radius_m/safety_margin_m/clearance_m instead of hardcoded 0.42; fitViewToContent uses observed_bounds_xy; map chip distinguishes frame_id!=map / no cells / stale; cache key uses generation:revision.
- environment_map.py: imports CLEARANCE/ROBOT_RADIUS/SAFETY_MARGIN from new safety_geometry (removes local 0.35 literals); scene_objects(..., gt_debug=False) raises RuntimeError when gt_debug false; validate_zone fails closed with code "perception_unavailable" when obstacles absent and gt_debug false (no fallback to GT obstacle provider); propose_zone_around accepts default_side_m (clicked zone path via perception.clicked_zone_polygon, returns polygon even if rejected); PROPOSAL_OBSERVATION_STANDOFF_M = 0.35.
- object_scan_planner.py: CLEARANCE_INFLATION_M 0.77 literal -> safety_geometry.CLEARANCE_M.
- operator_ui.py (602 lines changed): gt_debug gating (env + config), scenes cache empty when not gt_debug; camera TF cache with tolerance matching (60 ms) for frame assembly; perception engine built from configured perception_grid (origin_mode camera_start); click path moved from operator_selection pixel_to_map/robust_click_depth to perception.click_point_from_depth; _last_scan_result tracking exposed in /status; input counters; pelvis position cache; G1_OPERATOR_UI_PORT env override. (Details verified in Step 2.)
- perception.py: adds DEPTH_MIN_M/DEPTH_MAX_M (0.15/8.0), click_point_from_depth (robust depth + pixel_to_map + range guard), clicked_zone_polygon (square centered on click), decode_depth_image, depth_value_statistics percentiles, reproject_depth diagnostics (in_range/below_min/above_max counts), heading_endpoint_xy, OccupancyGrid configurable (extent/res/origin/z bands/origin_mode incl. anchor_on_camera), obstacle extraction, clicked obstacle semantics.
- reconstruct.py: tf_timestamp_tolerance handling, requested_pose_model, CLI/main rework.
- scan_manager.py: scan_coverage + scan_route imports reshaped, gating/abort logic additions around lines 610–950 (to be reviewed in Step 2).
- scan_route.py: minor (imports, plan_avoiding_route tweak).
- scene_registry.py: preview dir, entry metadata, scene_by_id/id_for_xml robustness.
- v3_nav.py: obstacle_provider import, CLEARANCE from zone_route literals removed; scene_ground_truth gated (Step 2.2 target).
- zone_adaptive.py, zone_follow.py, zone_route.py, zone_traj_opt.py, zone_reconstruct.py: switch to safety_geometry constants, obstacle_provider(gt_debug) plumbing, minor route changes.

Tests (modified): test_environment_map.py (+validate_zone fail-closed, +clearance 0.55/0.42/0.97 exposure, +console JS static checks), test_nbv_planner.py (clearance via safety_geometry), test_object_scan_planner.py, test_operator_ui_http.py (+status last_scan_result, +click proposal zone 1.5 m, +camera TF history eviction, +precision scale 0.3), test_perception.py (+281: clicked_zone_polygon, depth range rejection 0.15/8.0, axial depth reprojection, missing depth), test_perception_http.py, test_reconstruct_tf.py, test_scene_http.py, test_scene_registry.py, test_v3_scenes.py, test_v4_scenes.py, test_v53_poi_obstacle.py, test_zone_adaptive_launch.py, test_zone_route.py, test_zone_traj_opt.py.

New untracked files (pre-existing before tonight): gt_debug.py, safety_geometry.py, test_gt_execution_gate.py, test_safety_geometry.py, integration/ros2/test_scan_safety_config.py, integration/docs/ (7 docs), integration/tools/measure_g1_attitude.py, integration/tools/replay_rico_scan_plan.py.

Outside integration/ (left unstaged/untouched per policy): README_TEST_FULL_SYSTEM.md, deploy/deploy_mujoco/controllers/hands_leap.py, deploy/deploy_mujoco/run_sim.py, scripts/start_g1_scanner.sh, scripts/stop_g1_scanner.sh, scripts/check_g1_scanner_http.py (untracked).

### 0.4 compileall + git diff --check

- `PYTHONPYCACHEPREFIX=/tmp/pycache_night python3 -m compileall -q integration/scanner/ros_ws/src/g1_recon/g1_recon integration/ros2` -> exit=0. (Plain compileall first failed exit=1 with PermissionError writing into root-owned integration/ros2/__pycache__ — environment issue, not a syntax error; retried with PYTHONPYCACHEPREFIX to /tmp.)
- `git diff --check` -> exit=0, no output. PASS.

Last lines:
```
compileall exit=0
diffcheck exit=0
```

### 0.5 Container runtime check

- `docker ps`: g1_scanner Up About an hour. PASS.
- Processes (ps_exit=0): `python3 -m g1_recon.scan_manager` (pid 774), `python3 integration/ros2/m5_mission_node.py --config integration/config/mission_m5.yaml` (pid 838), `python3 -m g1_recon.operator_ui` (pid 879) — all running since 21:25.
- `curl -s http://127.0.0.1:8090/status` (curl_exit=0): JSON, camera.live=true, action="aborted", last_scan_result={state: abandonné, success:false}, zone.state=idle, scene locked rico, robot_pose=[33.15, 1.45, 2.66]. Runtime UP. Note: action "aborted" from a previous run — Step 5.5 recovery may be needed before a scan. Nothing restarted in this step.

Verdict Step 0: PASS.

### 0.6 Baseline commit

- Staged only explicit integration/ paths (53 files, +3396/-443). `git diff --cached --name-only | grep -v '^integration/' | wc -l` -> 0.
- Commit: `7ae4c65c3fc003b181aae3e7a876528548228857` "wip: pre-existing integration changes (UNVERIFIED, baseline before night tests)". exit=0.
- `git show --stat HEAD`: 53 files changed, 3396 insertions(+), 443 deletions(-).
- Left out (outside integration/, untouched): README_TEST_FULL_SYSTEM.md, deploy/deploy_mujoco/controllers/hands_leap.py, deploy/deploy_mujoco/run_sim.py, scripts/start_g1_scanner.sh, scripts/stop_g1_scanner.sh, scripts/check_g1_scanner_http.py (untracked).
- No secrets encountered among staged files (code, configs, docs only).

Verdict Step 0.6: PASS.
