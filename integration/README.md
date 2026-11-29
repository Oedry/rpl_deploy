# integration/ — socle d'intégration rpl_deploy × G1 Scanner

Branche de travail : `dev/3d_reconstruction`.
Référence d'architecture : `docs/INTEGRATION_ARCHITECTURE.md` (révision 3).

## Contenu

- `config/integrated_session.yaml` : configuration commune des futurs
  modules d'intégration (scène, variante G1, topics capteurs cibles,
  repères TF, calibration, interfaces de déplacement, périphériques
  optionnels, stockage, référence reconstruction). Les valeurs inconnues
  restent `null` ; les hypothèses de travail sont marquées
  `provisional: true`.

## Responsabilités (non négociables)

| Sous-système | Propriétaire |
|---|---|
| Simulation et robot | rpl_deploy |
| Contrôleurs de déplacement | rpl_deploy |
| Capteurs et acquisition (éditeur d'état, M3) | intégration autour du modèle rpl_deploy |
| Perception et reconstruction | G1 Scanner |
| Planification de scan (adaptée à la locomotion réelle) | G1 Scanner |
| Interface opérateur principale | G1 Scanner |
| Mains / manipulation | branche `dev/manipulation` |

## État (M2)

- Image fusionnée validée : `g1_scan:m2` (définie dans le dépôt scanner,
  `docker/Dockerfile.m2` — Ubuntu 22.04, ROS 2 Humble, MuJoCo 3.17.0,
  Open3D 0.17.0, NumPy < 2, onnxruntime, torch CPU, pygame).
- Résultats de validation : `docs/M2_VALIDATION.md`.
- **Rien n'est encore branché fonctionnellement** : aucun topic cible de
  cette config n'existe dans le sim (éditeur d'état = M3, injection
  /cmd_vel = M4). Les interfaces inconnues sont déclarées comme telles.
