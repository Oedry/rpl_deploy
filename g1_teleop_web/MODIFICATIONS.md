# 5 modifications à faire à la main (fichiers existants)

Les nouveaux fichiers de cette archive se copient tels quels à la racine du dépôt (mêmes chemins).

## 1. deploy/deploy_mujoco/run_sim.py
Juste AVANT la ligne `    pad_proxy = None` (celle qui précède `if loco is not None:` / `pad_proxy = _PadProxy(loco.pad)`), ajouter :

```python
    # Téléopération web (opt-in : TELEOP_ROS=1) : /g1/cmd_vel alimente la manette du
    # contrôleur tant que l'interface web publie (watchdog 0,5 s), sinon manette locale.
    teleop_src = None
    if loco is not None and os.environ.get("TELEOP_ROS", "0") == "1":
        sys.path.insert(0, os.path.join(REPO_ROOT, "deploy", "teleop_common"))
        from teleop_cmd_source import TeleopCmdSource
        from controllers.locomotion import AX_L2, AX_LX, AX_LY, AX_RX, DEADZONE
        from controllers.teleop_pad import RosTwistPad
        teleop_src = TeleopCmdSource.start()
        if teleop_src is not None:
            loco.pad = RosTwistPad(loco.pad, teleop_src, loco.max_cmd, DEADZONE,
                                   AX_LX, AX_LY, AX_RX, AX_L2)

```

## 2. deploy/deploy_mujoco/docker/compose.yaml
Dans `environment:` du service g1_simulation, sous `SIM_ROS2_SENSORS: "1"`, ajouter :
```yaml
      TELEOP_ROS: "1"           # le robot suit /g1/cmd_vel (interface web)
```

## 3. reconstruction/docker/compose.yaml
Sous `services:`, après le service `reconstruction`, ajouter (même indentation que `reconstruction:`) :
```yaml
  teleop:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: g1_teleop
    network_mode: host
    ipc: host
    volumes:
      - ../ros2_ws:/workspace/ros2_ws
      - ../tools:/workspace/tools
      - ../exports:/workspace/exports
      - ../../deploy/deploy_mujoco/docker/fastdds_udp.xml:/fastdds/fastdds_udp.xml:ro
    environment:
      - ROS_DOMAIN_ID=0
      - FASTRTPS_DEFAULT_PROFILES_FILE=/fastdds/fastdds_udp.xml
      - TELEOP_HOST=127.0.0.1
      - TELEOP_PORT=8080
      - TELEOP_HUMAN_MAX=0.6,0.4,1.0
      - TELEOP_AGENT_MAX=0.3,0.2,0.5
    command: python3 /workspace/tools/teleop/server.py
```

## 4. deploy/deploy_real/deploy_real.py  (robot réel)
a) En tête, avant `from legged_gym import LEGGED_GYM_ROOT_DIR` : `import os` et `import sys`.
b) Dans `Controller.__init__`, après `self.counter = 0` :
```python
        # Téléopération web (opt-in : TELEOP_ROS=1). Start / A / Select de la télécommande restent actifs.
        self.teleop = None
        if os.environ.get("TELEOP_ROS", "0") == "1":
            sys.path.insert(0, os.path.join(LEGGED_GYM_ROOT_DIR, "deploy", "teleop_common"))
            from teleop_cmd_source import TeleopCmdSource
            self.teleop = TeleopCmdSource.start()
```
c) Dans `run()`, juste après la ligne `self.cmd[2] = self.remote_controller.rx * -1` :
```python
        if self.teleop is not None and self.teleop.active():
            vx, vy, wz = self.teleop.velocity()          # SI, REP-103 ; zéro si estop
            mc = self.config.max_cmd
            self.cmd[0] = float(np.clip(vx / mc[0], -1.0, 1.0)) if mc[0] > 1e-9 else 0.0
            self.cmd[1] = float(np.clip(vy / mc[1], -1.0, 1.0)) if mc[1] > 1e-9 else 0.0
            self.cmd[2] = float(np.clip(wz / mc[2], -1.0, 1.0)) if mc[2] > 1e-9 else 0.0
```

## 5. .gitignore  (pour ne pas versionner le jeton secret)
```
reconstruction/exports/teleop_agent_token
```

## 6. (recommandé) deploy/deploy_mujoco/ros2_sensors.py, ligne ~275
La profondeur est publiée avec l'encodage `"16uc1"` (minuscules). Le standard ROS est `"16UC1"` ;
`cv_bridge` (utilisé par `rgbd_node.py`) peut refuser la version minuscule. Remplacer :
```python
            self._make_image(stamp, optical_frame, "16uc1", np.uint16, depth_mm)
```
par
```python
            self._make_image(stamp, optical_frame, "16UC1", np.uint16, depth_mm)
```

## 7. (test, puis à garder si ça aide) alléger la caméra de la simulation
Le rendu caméra (RGB + profondeur) est fait dans la boucle physique ; en rendu logiciel il peut la
bloquer et ralentir la simulation sous le temps réel. Dans `deploy/deploy_mujoco/docker/compose.yaml`,
`environment:` du service g1_simulation (valeurs à essayer, pas validées) :
```yaml
      SIM_D435_WIDTH: "320"
      SIM_D435_HEIGHT: "240"
      SIM_D435_RATE: "5"
```
Test A/B : relancer avec `SIM_D435_ENABLE: "0"`. Si le robot avance alors de ~0,3 m pour
`g1ctl forward --speed 0.2 --duration 1.5`, la caméra est bien la cause du ralentissement.

## Vérifier
```bash
cd reconstruction/tools/teleop && PYTHONPATH=. python3 test_teleop_core.py     # doit afficher "10 tests OK"
```
