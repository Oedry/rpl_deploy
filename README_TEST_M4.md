# README_TEST_M4 — Tester la correction du contrôleur et le pilotage autonome

Guide opérateur reproductible. Toutes les commandes de ce document ont été
exécutées réellement lors de M4 (voir REPORT_M4.md §12 pour les résultats).
Les rares commandes non testées sont explicitement marquées.

## 1. Prérequis

- Machine Linux hôte avec Docker, 14 Go RAM (limite conteneur 5 Go, déjà
  configurée dans les scripts).
- Image Docker **`g1_scan:m2`** (déjà construite en M2 — ne pas reconstruire) :
  ```bash
  docker image inspect g1_scan:m2 >/dev/null && echo OK
  ```
- GPU/amdgpu : `/dev/dri` doit exister (`ls /dev/dri`) — rendu depth EGL.
- Aucune manette, webcam, Leap Motion ou XR requis. Tout est optionnel.
- Environnement : `ROS_DOMAIN_ID=77` (par défaut dans les scripts) et
  `ROS_LOCALHOST_ONLY=1`.

## 2. Aucune construction nécessaire

L'image `g1_scan:m2` et le dépôt suffisent. Si l'image manquait, voir
`README_TEST_M3.md` §2 (build M2) — ne pas improviser de build.

## 3. Démarrage (commande unique)

```bash
scripts/m4_start.sh 60        # session M4 de 60 s en temps réel
```

Cela démarre le conteneur `m4_sim` : boucle physique réelle de `run_sim`
(PD 500 Hz, policy ONNX 50 Hz), pont de commande M4 (`PAD_CMD_BRIDGE=1`),
mode **manuel** au démarrage, robot debout sans manette.

> Par défaut la session tourne en headless temps réel (RTF ≈ 1.0).
> Le robot est visible uniquement via les logs — pour le voir, utiliser le
> viewer de `scripts/m3_start.sh M3_MODE=operator` (non couvert ici).

## 4. Vérifications pendant la session

**Le simulateur tourne et le robot tient debout :**
```bash
docker logs m4_sim 2>&1 | grep LOCO | tail -3
# attendu : pos=(...0.76) stable, aucune ligne [CHUTE]
```

**Le pont de commande est actif et publie son statut :**
```bash
docker exec m4_sim bash -c 'source /opt/ros/humble/setup.bash && timeout 6 ros2 topic echo --once /g1_pipeline/cmd_status'
# attendu : {"mode": "manual", "watchdog": "ok", ...}
```

**Mode autonome + marche avant (4 s à 0.2 m/s) :**
```bash
scripts/m4_sendcmd.sh 0.2 0.0 4
docker logs m4_sim 2>&1 | grep LOCO | tail -3
# attendu : cmd=[+0.20,+0.00,+0.00] et x qui augmente d'environ 0.4-0.6 m
```

**Rotation (3 s à 0.3 rad/s) :**
```bash
scripts/m4_sendcmd.sh 0.0 0.3 3
# attendu : cmd=[...,+0.30] et y qui varie
```

**Arrêt :**
```bash
scripts/m4_sendcmd.sh 0.0 0.0 2
# attendu : cmd=[+0.00,...] et pos qui se stabilise
```

**Watchdog (le robot s'arrête seul) :** ne rien publier pendant 2 s après un
mouvement, puis :
```bash
docker logs m4_sim 2>&1 | grep -E "WATCHDOG|STANCE"
# attendu : "[ARBITRE] WATCHDOG expiré ..." puis "[ARBITRE] STANCE forcée ..."
docker exec m4_sim bash -c 'source /opt/ros/humble/setup.bash && timeout 6 ros2 topic echo --once /g1_pipeline/cmd_status'
# attendu : "watchdog": "expired" (si aucune commande récente)
```

**Retour en mode manuel :**
```bash
docker exec m4_sim bash -c "source /opt/ros/humble/setup.bash && ros2 topic pub --once /g1_pipeline/mission_mode std_msgs/msg/String '{data: manual}'"
# ensuite, toute commande /cmd_vel est ignorée (compteur rejected_out_of_mode
# dans cmd_status) ; la manette reprend la main (A/L2 ou stick).
```

**Sonde M3 (pont d'état) — session séparée :**
```bash
scripts/m3_start.sh 40 &
sleep 10
docker exec m3_sim bash -c 'source /opt/ros/humble/setup.bash && python3 integration/ros2/test_m3_verify.py 15'
# attendu : TEST M3 : 29/29 PASS
scripts/m3_stop.sh
```

## 5. Tests automatisés (sans interaction)

```bash
# mapping actionneurs (34 tests, ~10 s)
docker run --rm --entrypoint /bin/bash -v "$PWD":/workspace -w /workspace \
  g1_scan:m2 -c 'python3 integration/ros2/test_m4_mapping.py'
# attendu : SUMMARY 34/34 PASS

# batterie complète M4.1 (unitaire + intégration, ~90 s)
docker run --rm --entrypoint /bin/bash -v "$PWD":/workspace -w /workspace \
  -e MUJOCO_GL=egl -e PAD_ALLOW_NO_PAD=1 -e PAD_CMD_BRIDGE=1 \
  -e ROS_DOMAIN_ID=77 -e ROS_LOCALHOST_ONLY=1 --device /dev/dri -m 5g \
  g1_scan:m2 -c 'source /opt/ros/humble/setup.bash && python3 integration/ros2/test_m4_cmd.py'
# attendu : SUMMARY 28/28 PASS

# stabilité headless 180 s (gate M4.0, ~60 s)
docker run --rm --entrypoint /bin/bash -v "$PWD":/workspace -w /workspace \
  -e MUJOCO_GL=egl -e PAD_ALLOW_NO_PAD=1 --device /dev/dri -m 5g \
  g1_scan:m2 -c 'python3 integration/ros2/m4_stab_sim.py 180 /tmp/gate.csv'
# attendu : "t_fall_s": "none", "z_min": 0.733
```

## 6. Arrêt

```bash
scripts/m4_stop.sh
# attendu : "[m4_stop] propre : aucun conteneur m4_ restant."
docker ps -a --format '{{.Names}} {{.Status}}' | grep m4_ || echo propre
```

## 7. Dépannage

| Symptôme | Cause / solution |
|---|---|
| `image absente` | construire g1_scan:m2 (README_TEST_M3 §2) |
| `[m4_start] le conteneur s'est arrêté immédiatement` | lire les logs imprimés ; souvent `/dev/dri` absent (EGL) |
| `ModuleNotFoundError: rclpy` | environnement ROS non sourcé — utiliser les scripts (ils sourcent) |
| Aucun effet des commandes | vérifier `cmd_status` : mode `manual` ? → publier `autonomous` ; ROS_DOMAIN_ID différent entre émetteur et simulateur |
| `watchdog: expired` inattendu | normal : aucune commande depuis > 0.5 s ; publier en continu (10 Hz) via `m4_sendcmd.sh` |
| `[PAD] ERREUR : aucune manette` | lancer avec `PAD_ALLOW_NO_PAD=1` (les scripts le font) |
| EGL / `Exception ignored in Renderer.__del__` | bruit cosmétique en fin de run — ignorable |
| RAM | le conteneur est limité à 5 Go ; ne pas lancer deux sessions simultanées |

## 8. Résultats attendus (résumé)

- Robot debout indéfiniment (aucune `[CHUTE]`), z ≈ 0.76 m.
- Mode autonome : marche avant/rotation/arrêt répondant aux commandes.
- Aucune commande pendant 0.5 s en autonome → `WATCHDOG expiré`, puis
  `STANCE forcée` après ~1 s : le robot s'immobilise (déplacement < 0.05 m).
- Commandes latérales (vy ≠ 0) rejetées (compteur `rejected_lateral`).
- Aucune réutilisation de commande après un changement de mode.

## 9. Limitations

- **Fonctionnel (testé)** : mapping actionneurs, stabilité debout, marche
  autonome vx/wz, watchdog, arbitrage, rejet latéral, statut.
- **Simulation approximative** : capteurs RGB-D simulés (M3), pas de LiDAR
  par défaut.
- **Calibration physique inconnue** : variante réelle du G1 du hackathon
  non confirmée ; limites de commande PROVISOIRES (clamp 0.5 m/s / 0.8 rad/s)
  non caractérisées.
- **Non implémenté** : correction du verrou STAND/WALK interne de `rpl_lane`
  (M5a), planificateur de trajectoire (M5+), latéral (jamais supporté par la
  politique), mode opérateur viewer + pont M4 simultanés (testé uniquement
  headless).
- **Non testé** : mode 43 DOF en stabilité longue (mapping seul validé).
