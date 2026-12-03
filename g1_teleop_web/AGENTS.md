# Instructions pour les agents (Mistral Vibe et autres)

Ce dépôt pilote un robot humanoïde Unitree G1 (simulation MuJoCo et robot réel).

- **Piloter le robot** : lire et respecter `reconstruction/tools/teleop/AGENT_GUIDE.md`. On ne pilote
  que par `reconstruction/tools/teleop/g1ctl.py` ; ne jamais contourner les garde-fous du serveur.
- **Ne pas modifier** sans demande explicite de l'utilisateur : la logique de sécurité
  (`reconstruction/tools/teleop/teleop_core.py`), les contrôleurs (`deploy/deploy_mujoco/run_sim.py`,
  `deploy/deploy_real/deploy_real.py`) et les plafonds de vitesse.
- **Contrat ROS 2** (identique simulation / réel) : `/g1/cmd_vel` (Twist SI), `/g1/teleop/estop` (Bool),
  `/g1/mid360/points`, `/g1/d435i/...`, avec TF. Ne pas ajouter de logique spécifique au simulateur
  dans la reconstruction.
- Tests de la logique de sécurité : `cd reconstruction/tools/teleop && PYTHONPATH=. python3 test_teleop_core.py`.
