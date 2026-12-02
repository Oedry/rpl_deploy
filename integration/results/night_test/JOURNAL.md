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

## Step 1 - Full unit test inventory

### 1.1 Inventory

42 test files in integration/scanner/ros_ws/src/g1_recon/test/, 7 in integration/ros2/. Needs ROS = imports rclpy; mujoco = imports mujoco; /workspace/data or assets = needs data dir. Flags from import grep (see journal log step1):

| File (g1_recon/test/) | ROS | mujoco | data/assets | Result (container pytest) |
|---|---|---|---|---|
| test_adaptive_scan.py | no | no | no | 7 passed |
| test_completeness.py | no | no | no | 3 passed |
| test_depth_raycast.py | yes | yes | no | 1 failed, 5 errors (C) |
| test_environment_map.py | yes | no | yes | 7 failed, 14 passed (C+A) |
| test_extract_http.py | no | no | no | 4 failed (C: port in use) |
| test_gt_execution_gate.py | no | no | no | 1 failed, 2 passed (A: brittle string) |
| test_mesh_extract.py | no | no | no | 16 passed |
| test_mesh_ops.py | no | no | no | 15 passed |
| test_motion_adapter.py | no | no | no | 5 passed |
| test_nbv_planner.py | no | no | no | 1 failed, 4 passed (C: no nbv_offline module) |
| test_object_scan_planner.py | no | no | no | 6 passed |
| test_operator_selection.py | no | no | no | 11 passed |
| test_operator_ui_http.py | yes | no | no | 8 failed, 10 passed (C+A, see below) |
| test_perception.py | no | no | no | 37 passed (regression check vs known 37 passed: OK) |
| test_perception_http.py | yes | no | no | 7 errors (C: /workspace missing) |
| test_pose_refine.py | no | no | no | 4 passed (90 s) |
| test_recon_quality.py | no | no | no | 10 passed |
| test_recon_result_delivery.py | no | no | yes | 19 passed |
| test_reconstruct_tf.py | no | no | no | 3 passed |
| test_safety_geometry.py | no | no | no | 1 passed |
| test_scan_coverage.py | no | no | no | 4 passed |
| test_scan_route.py | no | no | no | 11 passed |
| test_scene_backend.py | yes | yes | no | 5 errors (C: unitree meshes missing) |
| test_scene_http.py | yes | no | no | 7 failed (A: gt_debug=false behavior + C) |
| test_scene_registry.py | no | no | yes | 2 failed, 9 passed (C: scenes/meshes missing) |
| test_simulated_walker.py | no | no | no | 4 passed |
| test_surface_accuracy.py | no | no | no | 3 passed |
| test_texture_bake.py | no | no | no | 5 passed |
| test_v3_scenes.py | no | yes | yes | 6 failed, 5 passed (C: /workspace, mujoco scenes) |
| test_v4_scenes.py | no | yes | yes | 13 failed, 24 passed (C: data dir) |
| test_v52_recon_quality.py | no | no | yes | 2 failed, 3 passed (C: mug OBJ assets missing) |
| test_v53_poi_obstacle.py | no | no | yes | 6 passed |
| test_viewpoint_planner.py | no | no | no | 3 passed |
| test_zone_adaptive_launch.py | yes | no | no | 3 passed, 1 skipped, 5 errors (C: /workspace) |
| test_zone_adaptive_v49.py | no | no | no | 5 passed |
| test_zone_launch_gate.py | yes | no | no | 7 errors (C: /workspace) |
| test_zone_metrics.py | no | no | no | 5 passed |
| test_zone_recon_memory.py | yes | no | no | 4 passed |
| test_zone_route.py | no | no | no | 7 passed |
| test_zone_scene.py | no | yes | no | 3 failed, 2 passed (C) |
| test_zone_selection.py | no | no | no | 9 passed |
| test_zone_traj_opt.py | no | no | no | 19 passed |

integration/ros2/: test_m3_verify.py (script, needs live sim topics -> Step 5, NOT RUN here); test_m4_cmd.py 34/34 PASS; test_m4_mapping.py 34/34 PASS (needs cwd=/rpl: run from integration/ros2 it fails with relative XML path — environment); test_m5_fsm.py 11/11 PASS (regression check vs known 11 passed: OK); test_p6_safety.py 30/30 PASS; test_scan_safety_config.py PASS ("capture gate still rejects pitch"); test_dds_discovery.py exit=0, discovery OK (1 message received), benign teardown RCLError "publisher's context is invalid". Note: ros2 tests are standalone scripts, not pytest files (pytest run gives exit 5 "no tests ran").

### 1.4 Failure classification (with evidence)

Environment (C) — /workspace does not exist in this container (verified: `ls /workspace` -> No such file or directory; also nbv_offline module absent, /rpl/integration/scanner/assets/object_library absent, unitree_ros meshes absent):
- test_perception_http.py (all 7 errors): FileNotFoundError /workspace/config/operator_ui.yaml (test reads config from /workspace).
- test_zone_adaptive_launch.py, test_zone_launch_gate.py (errors): same /workspace/config/operator_ui.yaml.
- test_v3_scenes.py (partly): /workspace/config/scan.yaml; scene data missing.
- test_v4_scenes.py (13 failed): data files under /workspace/data/v4_scenes missing.
- test_environment_map.py (7 failed): 5 need /workspace/data/v4_scenes/*/ground_truth.yaml; 2 more assert `has_gt` — GT-gated tests, same root cause + Lot 1 GT gating (A/C mix).
- test_depth_raycast.py: KeyError 'scène inconnue : f9_realiste_socle' at scene_registry.py:310 — scene XMLs not in registry (data missing).
- test_scene_registry.py: expects scenes {box_simple, f1_sol, f2_socle, f3_socle_obstacle_lateral, n1_socle} subset; missing from registry (data) + meshes pelvis.STL missing.
- test_scene_backend.py (5 errors): pipeline_backend.py:152 MuJoCo can't open unitree_ros STL meshes.
- test_nbv_planner.py: ModuleNotFoundError nbv_offline (test_nbv_planner.py:72).
- test_v52_recon_quality.py: assets/object_library/025_mug missing (v4_scenes.py:67).
- test_extract_http.py (4 failed): OSError Errno 98 Address already in use — transient port contention during the run (ports free afterwards, verified via /proc/net/tcp).
- test_operator_ui_http.py: test_signal_really_terminates_ui x2, test_mesh_delivery, test_artifact_and_zip — same Errno 98 (ports 8191/8192 free after the run).

Caused by recent changes (A) — tests stale vs intended Lot 1 fail-closed behavior:
- test_gt_execution_gate.py::test_camera_click_and_object_goal_do_not_use_default_scene_data: asserts literal "live RGB-D occupancy grid is not connected" in scan_manager.py source; actual source has it split across two string lines (scan_manager.py:662: "…occupancy grid is not " / "connected"). Test too brittle — TEST BUG, will fix in Step 2 and re-run.
- test_scene_http.py: asserts 'aperçu' in error for diagnostics; actual message 'scene diagnostics disabled (gt_debug=false)' — intended gt_debug gating; test not updated.
- test_operator_ui_http.py::test_scene_select_resets_perception_grid: expects 200 scene selection; now 400 'scene selection is disabled (gt_debug=false)' — intended gating; test stale.
- test_operator_ui_http.py::test_camera_click_http_proposes_small_zone_around_measured_point: /selection/propose returns 400 — to investigate in Step 2 (candidate genuine regression in propose path).
- test_operator_ui_http.py::test_preview_rect_poi_checks_derived_poi_ring and test_zone_validate_poi_reaches_stored_plan: fail-closed message 'no sufficiently fresh RGB-D occupancy map is available' — to investigate in Step 2.1 (harness may not feed a live grid; or regression).
- test_operator_ui_http.py::test_status_is_json..., test_status_exposes_object_scan_outcome: still PASS (known-good regressions intact).

No regression found in the previously-verified tests: test_perception.py 37 passed; test_operator_selection.py 11 passed; test_m5_fsm.py 11/11; test_scan_safety_config.py PASS; test_operator_ui_http.py -k "status_is_json or status_exposes_object_scan_outcome" passed within the full-file run.

### 1.5 Commit
Commit "docs(night): step 1 inventory + container test run" (60 files).

## Step 2 - Targeted review of Lot 1 changes

### 2.1 Fail-closed no-live-grid
- Function level: `validate_zone(polygon, 2.0)` sans obstacles ni gt_debug -> ok=False, code="perception_unavailable", message "A live RGB-D occupancy map is required; unknown space cannot be treated as free." (environment_map.py:253-263). PASS (test_validate_zone_without_obstacles_fails_closed).
- Pas de fallback silencieux : `obstacle_provider()` lève RuntimeError "scene obstacles are diagnostic-only... (gt_debug=false)" (zone_follow.py:40-44). PASS.
- HTTP level, ROOT CAUSE FOUND for 3 stale tests: the ui_app harness posted /zone/validate BEFORE the asynchronous first perception ingest completed (frames_ingested==0 at validate time, ingest succeeds ~ms later — verified with an ingest spy: {"ingested": true, "points": 19200}). With Lot 1's gate this yields a refusal; pre-Lot 1 the GT fallback ([] obstacles) masked the race. Fix (test-only): _wait_perception_ready() in the ui_app fixture polls /environment/map until frames_ingested>0.
- HTTP contract observed: /zone/validate returns HTTP 200 with body ok=false+code=perception_unavailable (gate payload); /selection/propose raises SelectionError -> HTTP 400. New tests: test_zone_validate_refused_when_no_live_grid (forced frames_ingested=0 -> refusal), test_zone_validate_uses_live_grid_when_available (ok=True with grid). PASS x14 (test_night_lot1_failclosed.py).

### 2.2 GT isolation (test_no_gt_in_execution.py, 2 passed)
AST scan of operator_ui, scan_manager, scan_route, viewpoint_planner, v3_nav, zone_follow, perception, operator_selection, m5_mission_node (integration/ros2). EVERY hit listed (all GUARDED; the test fails on any UNGUARDED hit):
- operator_ui.py:300 (init scenes cache, if self.gt_debug), 750-754 + 774 (/scenes + /scene/preview handlers behind `if not node.gt_debug: return 404` early-return), 1110-1112 (scene_status, if self.gt_debug), 1146+1161-1185 (_handle_scene_select_gt, called only from handle_scene_select behind the gate at 1128-1131), 1458-1460 (objects/targets block, if self.gt_debug), 1726 (_store_zone_plan scene_xml, if self.gt_debug), 1762 (plan reuse scene comparison, if self.gt_debug), 1924 (handle_selection_propose GT objects, if self.gt_debug).
- scan_manager.py:951: metadata_name = "ground_truth.yaml" if self.gt_debug else "scan_metadata.yaml" (ternary on the flag).
- v3_nav.py:40,42 and zone_follow.py:46,48,53 (incl. the "wall" name skip) — inside functions that raise RuntimeError without gt_debug=True (opt-in contract "gt_debug=false").
- scan_route.py, viewpoint_planner.py, perception.py, operator_selection.py, m5_mission_node.py: NO hits. No hardcoded "wall" outside zone_follow.obstacle_provider (GT parsing, gated).
Verdict: execution path is vision-only. PASS.

### 2.3 safety_geometry
- test_safety_geometry.py (existing): 0.55/0.42/0.97. New tests: override G1_ROBOT_RADIUS_M=0.60 -> CLEARANCE 1.02; lower/invalid ("0.54","0.3","-1","nan","abc") raise ValueError (safety_geometry.py:13-19). PASS.
- Leftover literal grep (planners, excluding comments/strings): NO 0.77 and NO 0.35 clearance literals remain (object_scan_planner CLEARANCE_INFLATION_M = safety_geometry.CLEARANCE_M; environment_map imports the shared constants). Remaining 0.35 hits are UNRELATED constants: environment_map.PROPOSAL_OBSERVATION_STANDOFF_M=0.35 (proposal standoff, not clearance), recon_quality.OBJECT_RADIUS_M=0.35, perception.FREE_IF_HIT_RATIO_BELOW=0.35 (classification ratio), v3_scenes/v4_scenes geometry comments, console_page JS KX/KY. Enforced by test_planners_import_shared_constants_not_literals. PASS.

### 2.4 clicked zone / click depth
Covered by existing (passing) tests: test_perception.py::test_clicked_zone_polygon_is_centered_and_uses_configured_side, test_camera_click_rejects_depth_outside_configured_range (0.15/8.0 m), test_camera_click_depth_is_axial_metres..., test_camera_click_rejects_missing_valid_depth; HTTP: test_camera_click_http_proposes_small_zone_around_measured_point (default side 1.5 m from operator_ui.yaml default_zone_side_m; polygon returned even if planning rejects). All PASS after the harness race fix.

### 2.5 last_scan_result
- /status exposes last_scan_result {state, success, message} (test_status_exposes_object_scan_outcome PASS). States: "en cours"/"réussi"/"abandonné" (console_page renderScanOutcome).
- UI JS: doScanObject uses renderScanOutcome(scanOutcomeFromResponse(j)) — a response WITHOUT state/success/error fields maps to {state:"abandonné", success:false, message:"No scan result was returned."}; .catch renders abandonné too. The object-scan path no longer prints "started" unconditionally. Remaining literal "Scan started" at console_page.py:1321 belongs to the ZONE route launch (doScan, zone mode) which checks `j.error` explicitly first — different feature, kept.

### 2.6 FSM ERROR detail
m5_mission_fsm.py:137-138,168-172: every transition to ERROR fills detail (from reason, else "mission entered ERROR"/"forced transition to ERROR"); detail exposed in payload. Covered by test_m5_fsm.py checks 4b — 11/11 PASS (re-run in Step 1).

### New test files added (Step 2)
- test/test_no_gt_in_execution.py — 2 passed (AST GT-isolation scan + helper opt-in raises).
- test/test_night_lot1_failclosed.py — 12 passed (fail-closed function/HTTP, safety_geometry overrides, literal-grep guard).
Verdict Step 2: PASS (tests only; NO production code modified).

## Step 3 - Planning/geometry property tests (synthetic grids)

File: test/test_night_planning_geometry.py — 5 passed, 3 xfailed (FINDING). Constants from scan.yaml (read-only): min_depth 0.28, vfov 43.0, hfov 55.418, pitch_down 0.8308, base_to_camera [0.05366, 0.01753, 0.47387], standing 0.793. Grids 16 m / 0.05 m.

### 3.1 Viewpoint ring radius — FINDING (correctness/safety)
- Formula (viewpoint_planner.py:88-89,165): candidate = bounding_radius_m + min_depth_m, +5 cm steps (max 200) until FOV fit valid. NO robot-radius term.
- Measured (container): clicked object bounding radius 0.03 m -> ring radius = 0.46 m (0.31 start + 3 FOV steps). Required >= 0.03 + 0.55 = 0.58 m. FAIL as xfail FINDING: 0.46 < 0.58. Matches the known past failure (ring of 12 views centered on clicked point at radius < robot radius).

### 3.2 Long wall 5 cm behind the object — FINDING (safety)
- Raw ring (12 viewpoints, r=0.46): viewpoints INSIDE occupied cells = 0; within 0.55 m of occupied cells = 12/12 (wall 6 m at 5 cm behind object).
- Planned route: plan_avoiding_route ABORTS with ValueError "obstacle clearance covers the whole orbit ring" — the wall's capped clearance circles (r<=1.2 + 0.97) engulf the entire 0.46 m ring. Scan impossible near a wall; no omission/sliding happens (abortion instead).
- xfail FINDING test asserts no planned viewpoint within robot radius of occupied cells.

### 3.3 Free space — PASS
12 viewpoints on a free ring: route planned, 12 ordered waypoints. Success threshold unchanged: scan_manager.py:794 "minimum_fraction=11.0 / 12.0" and :956 "coverage_ratio >= 11.0 / 12.0"; coverage_fraction(set(range(11))) == 11/12 >= threshold, set(range(10)) < threshold.

### 3.4 Unknown space — PASS
Waypoint (2.0, 2.0) in never-observed cells: classify()==CODE_UNKNOWN; safety_report([...]) -> ok=False with [(2.0,2.0)] in unknown_waypoints; observed waypoint (-3,0) not flagged. Unknown never treated as free (perception.py:519-534).

### 3.5 Motion primitives — PASS (report)
- CmdVelMotionAdapter always publishes (vx, 0.0, wz): vy is always 0 (cmd_vel_adapter.py:91). unicycle_command returns a 2-tuple (vx, wz) — no vy exists.
- Generated closed-loop route (93 commands to a 45° target): max |wz| while vx>0 = 0.637 rad/s (bound: vx>0 requires |heading_error| <= 20°, wz = clamp(2.0*heading_error, max_wz) -> <= 0.698 rad/s). Simultaneous vx+wz IS allowed by the code.

### 3.6 Obstacles as circles — FINDING (safety)
- perception.py:101 OBSTACLE_MAX_R_M = 1.2; obstacles() (perception.py:493-516) caps radius at 1.2 m, one circle per CONNECTED component.
- 6 m wall -> ONE connected component -> ONE circle r=1.2 m centered mid-wall: 2.4 m of the 6 m covered, 3.6 m UNCOVERED (1.8 m beyond each cap on both sides... measured: uncovered = 6 - 2*1.2 = 3.6 m). xfail FINDING: capped circle does not cover the wall; planner can cut through the wall ends.

### FINDINGS (Step 3 summary)
- FINDING-3.1 (correction): orbit radius ignores robot radius (0.46 m measured vs 0.58 m required) — viewpoint_planner.py:88.
- FINDING-3.2 (safety): with a wall behind the object, plan_avoiding_route aborts ("obstacle clearance covers the whole orbit ring"); scan impossible — scan_route.py:232+.
- FINDING-3.6 (safety): obstacle circle radius cap 1.2 m leaves 3.6 m of a 6 m wall uncovered by its clearance circle — perception.py:101,512.
Verdict Step 3: PASS (5 passed, 3 xfailed FINDINGs; no production change).

## Step 4 - Level B tests (container)

- test_operator_ui_http.py FULL: **18 passed, 0 failed** in 62.5 s, exit=0 (log step4_operator_ui_http_full2.log). Known benign noise: ExternalShutdownException warnings at teardown (28 occurrences) — not failures.
- ROOT CAUSE of the 4 "Address already in use" failures (signal x2, mesh_delivery, artifact_and_zip): the container session exports G1_OPERATOR_UI_PORT=8090 (Lot 1 env override, present in /proc/879/environ of the live UI). The spawned test UIs inherited it and bound 8090 — the LIVE UI's port — instead of their configured 8191/8192/8197/8199. Fix (test-only): _spawn_ui pops G1_OPERATOR_UI_PORT from the child env. After fix: the 4 tests pass together, then the FULL file passes 18/18.
- test_m5_fsm.py: 11/11 PASS (exit 0).
- test_m4_cmd.py: 34/34 PASS (exit 0).
- test_m4_mapping.py: 34/34 PASS (exit 0; needs cwd=/rpl — relative scene path otherwise).
- test_p6_safety.py: 30/30 PASS (exit 0; script, not pytest).
- test_scan_safety_config.py: PASS ("capture gate still rejects pitch"), exit 0.
Verdict Step 4: PASS.

## Step 5 - Runtime verification (container g1_scanner, live)

Environment: container UP at step start (scan_manager pid 774, m5_mission_node 838, operator_ui pid 879 port 8090, ROS_DOMAIN 77). All reads read-only except the 5.5 recovery publish mandated by the prompt.

### 5.1 /environment/map + /status (READ-ONLY) — evidence captured

Raw log: logs/step5_readonly.log (curl exit=0 both).

- /status: camera {state: direct, live: true, age_s: 0.42}, robot_pose [28.8213, -1.4034, -2.9091], action "aborted", coverage {0/12 sectors}, last_scan_result {state: abandonné, success: false}, zone idle. (Full JSON in log.)
- /environment/map (plain read): source rgbd fresh=True, frames_seen 5024 / frames_ingested 1516 / rejected_move 3508 / last_error None, cells_known 27873 (free 22609, occupied 5264), obstacles 29.
- Live read with diagnostics enabled (transcribed from the session output; the raw log for THIS read was not saved and the container later died, so the values are not independently re-capturable): depth_pixels_in_range=639449, points_camera=39779, points_after_tf=39779, points_xy_in_bounds=35777, cells_known=27873, obstacles=29, clearance_m=0.97, robot_radius_m=0.55, safety_margin_m=0.42 exposed at top level of /environment/map. points_camera>0 and cells_known>0 — the HANDOFF 0.2 "do not declare depth fix resolved until..." condition is met live. Verdict 5.1: PASS (raw evidence for the plain read; caveat noted for the diagnostics read).

### 5.2 scan via /scan_object — NOT RUN

Precondition failed: /g1_pipeline/loco_state shows stand_forced=false, stand_command=1.0, cmd [-0.150, 0.093, -0.035], mode manual (raw log logs/step5_loco_state_full.log). Topics present: /g1_pipeline/{loco_state,mission_cmd,mission_mode,mission_state}, /scan/view_event (logs/step5_loco_state.log). With loco not in the expected forced-stand state the scan gate conditions were not met. NOT ATTEMPTED.

### 5.3 Camera rate — FINDING (performance/degraded)

ros2 topic hz /rgbd... (raw log logs/step5_camera_hz.log): average rate 0.692–0.693 Hz (window 10–12, min 1.385 s max 1.553 s, std ~0.05 s). Historical reference 2.3–2.9 Hz → the depth pipeline runs at ~25–30 % of its usual rate. FINDING-5.3 (performance): live camera rate 0.692 Hz, degraded vs 2.3–2.9 Hz reference; consequence: perception ingest 1516/5024 frames, rejected_move 3508 (motion gating rejects most frames).

### 5.4 Scan attempt decision — NOT ATTEMPTED (documented)

Conditions NOT healthy at decision time: (a) camera rate degraded (5.3), (b) stand_forced=false (5.2), (c) FSM state ERROR with action=aborted (5.5), (d) last_scan_result abandonné, coverage 0/12. Per prompt rules the scan was not attempted; blocker recorded instead.

### 5.5 FSM ERROR state + recovery attempt — BLOCKER

- /g1_pipeline/mission_state: {"state": "ERROR", "mission_id": "m5_1796160499", "detail": "scan échoué:", history_len 7} (raw logs/step5_mission_state.log).
- Prompt-mandated recovery, attempt 1 (exact command from prompt): `ros2 topic pub --once /g1_pipeline/mission_cmd std_msgs/msg/String '{data: safe_stop}'` → node log: "[WARN] [1796167396.386460230] [m5_mission_node]: [M5] mission_cmd JSON invalide" (logs/step5_runtime_logs.log). State unchanged (logs/step5_safe_stop.log).
- Attempt 2 (corrective, JSON body): `{data: "safe_stop"}` → same WARN at 1796167445.716 (logs/step5_safe_stop2.log, step5_runtime_logs.log). State still ERROR.
- BLOCKER-5.5: m5_mission_node rejects both the prompt's plain-string command and a JSON {"data": ...} body on /g1_pipeline/mission_cmd ("mission_cmd JSON invalide"). The expected JSON schema of mission_cmd is not documented in the prompt; the FSM ERROR could not be cleared remotely. Two attempts made, stopped per max-attempts rule.
- Root cause of the FSM ERROR (prior evidence, /tmp/g1_scanmgr.log of the PREVIOUS scan session, container now dead so raw copy impossible — transcribed): 10× "transit waypoint timed out: pose target not reached within 90.0 s" (21:16→21:41) then "stable image window not available within 20 s" → "scan échoué:". Consistent with FINDING-3.1/3.2 (orbit ring too small / route abort): the robot cannot reach the planned waypoints.
- Observation: robot_pose moved ~4.5 m since Step 0 ([33.15, 1.45, 2.66] → [28.82, -1.40, -2.91]) while /cmd_status last_cmd is all-zero and mode is manual — unexplained sim-side displacement, recorded as observation only.

### Container lifecycle (observation)

Container g1_scanner Exited (137) at ~07:28 CET, ~7 h after the last evidence capture (00:24). SIGKILL — external kill or OOM; nothing in this session's actions targets the container lifecycle (last docker exec before death: the attempt-2 publish). NOT restarted: the runtime phase was already closed (5.4 not attempted, 5.5 blocked), and a fresh restart would create a new runtime session inconsistent with the recorded findings.

Verdict Step 5: PARTIAL — 5.1 PASS (with transcription caveat), 5.2 NOT RUN (precondition), 5.3 measured → FINDING, 5.4 correctly skipped, 5.5 BLOCKER (recovery command rejected; FSM ERROR persists until container death).

## Step 7 - Push (fin de run)

Pré-vérifications (sorties brutes) :
```
git branch --show-current -> dev/3d_reconstruction
git remote -v -> origin git@github.com:Oedry/rpl_deploy.git (fetch/push)
git status -sb -> ## dev/3d_reconstruction...origin/dev/3d_reconstruction [ahead 27]
git log --oneline origin/dev/3d_reconstruction..HEAD -> 27 commits (8 nuit + 19 préexistants locaux, base 7ae4c65 et avant)
```
La branche contient 27 commits non poussés : les 8 commits « night » au-dessus de l'historique local préexistant (M5a..M5d, baseline 7ae4c65). Poussée unique, sans force.

Push effectué : `8ca647c..e48176a dev/3d_reconstruction -> dev/3d_reconstruction` (exit 0, sans force). Ce dernier commit (portée du push) est local par construction — post-push.
