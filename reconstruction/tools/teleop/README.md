# Téléopération web du G1

Interface web (flux D435i, manette ou clavier) + garde-fous + CLI pour l'agent Mistral Vibe.
Elle ne parle que ROS 2 : **identique en simulation et sur le vrai G1**.

```
 navigateur (manette/clavier) ──HTTP──► server.py ──► /g1/cmd_vel (Twist SI, 20 Hz)
 Mistral Vibe ──g1ctl──────────HTTP──►    │       └─► /g1/teleop/estop (Bool, 20 Hz)
                                          ▲
                       /g1/d435i/color|depth, lidar_overlay (images ROS 2)
                                          │
      simulation : run_sim.py (TELEOP_ROS=1)   ou   réel : deploy_real.py (TELEOP_ROS=1)
```

## Lancer

```bash
# simulation
docker compose -f deploy/deploy_mujoco/docker/compose.yaml up
docker compose -f reconstruction/docker/compose.yaml up teleop
# → http://127.0.0.1:8080  (appuyer sur un bouton de la manette pour qu'elle soit détectée)
```

Sans ROS (démo de l'interface) : `TELEOP_FAKE=1 python3 server.py`.

**Robot réel** : lancer `deploy_real.py` avec `TELEOP_ROS=1` dans un shell où ROS 2 Humble est sourcé,
même `ROS_DOMAIN_ID` (0) et même profil Fast DDS UDP que l'interface. Sans rclpy, `deploy_real.py`
ignore la téléop (message `[TELEOP] ROS 2 indisponible`) et garde la télécommande.

## Commandes

| | Clavier | Manette (mapping « standard ») |
|---|---|---|
| Avant / arrière | W / S | stick gauche ↕ |
| Pas chassé | A / D | stick gauche ↔ |
| Rotation | Q / E | stick droit ↔ |
| Homme mort | toucher une touche de mouvement | **RB maintenu** |
| Arrêt d'urgence | Échap | B ou Back |
| Vitesse | `[` / `]` | croix haut / bas |

Relâcher RB / les touches, ou perdre le focus de l'onglet, remet la consigne à zéro.

## Garde-fous (`teleop_core.py`, testés)

- Humain prioritaire sur l'agent ; l'agent n'agit que **armé par l'opérateur** ; désarmé à chaque reset d'urgence.
- Agent : 0,3 / 0,2 m/s, 0,5 rad/s, 3 s max par ordre. Humain : 0,6 / 0,4 m/s, 1 rad/s × curseur (50 % par défaut).
- Rampes d'accélération ; arrêt d'urgence verrouillé, levé seulement par l'opérateur dans l'interface.
- Côté robot : watchdog 0,5 s (serveur arrêté → plus de commande web) et arrêt d'urgence = vitesse nulle.
- Serveur lié à `127.0.0.1`, jeton obligatoire, contrôle du `Host` (anti DNS-rebinding), jeton agent distinct du jeton UI.

## Limites à connaître

- **Ce n'est pas un arrêt d'urgence matériel.** Il met la vitesse à zéro ; l'arrêt matériel du G1 reste la
  télécommande Unitree (Select = sortie en damping dans `deploy_real.py`). Garder la télécommande à portée.
- Le jeton de l'interface est servi par la page : un processus local malveillant pourrait le récupérer.
  Les garde-fous protègent contre les erreurs, pas contre un agent actif qui chercherait à les contourner.
- La sim `rpl_lane_43dof.yaml` a `max_cmd = [1.0, 0.0, 1.0]` : pas de déplacement latéral dans cette config.

## Tests

```bash
cd reconstruction/tools/teleop && PYTHONPATH=. python3 test_teleop_core.py
```
