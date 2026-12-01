# G1 Scanner : UI, mission et stockage

## Console HTTP

`g1_recon.operator_ui` démarre un `ThreadingHTTPServer`; l’adresse vient de `operator_ui.yaml` (`127.0.0.1:8090` par défaut), le port peut être remplacé par `G1_OPERATOR_UI_PORT`. Dans le conteneur du script intégré, le réseau host rend ce loopback accessible depuis l’hôte.

### Endpoints principaux

| Endpoint | Usage |
|---|---|
| `GET /` | page console intégrée |
| `GET /status` | JSON : caméra, action, pose robot, couverture, zone, scène et compteurs de pipeline |
| `GET /environment/map` | référence de scène + statut/carte capteur (`perception.map`) + pose robot |
| `GET /stream.mjpeg`, `/frame.png`, `/depth.png` | caméra couleur MJPEG/JPEG et depth PNG millimétrique pour inspection |
| `GET /mesh`, `/mesh/latest.ply`, `/mesh/artifact`, `/mesh/package.zip` | état et livraison de la dernière reconstruction |
| `GET /scenes`, `/scene/preview` | registre et aperçu des scènes |
| `POST /click`, `/extract` | sélection dans la caméra ou extraction régionale |
| `POST /zone/validate`, `/selection/propose`, `/zone`, `/zone_preview` | proposition, validation pure et exécution d’une zone |
| `POST /scan` | démarre le scan objet de la sélection courante |
| `POST /drive`, `/precision`, `/stop` | conduite manuelle, vitesse réduite optionnelle, arrêt |
| `POST /scene/select` | sélection de scène si le backend l’autorise |

`/status` est une réponse JSON indépendante de la carte. La carte capteur est imbriquée sous `perception` dans `/environment/map`; l’interface interroge ces deux endpoints séparément.

## Carte top-down, BEV et référence

La page présente une carte orthographique, une caméra et une vue 3D de référence. Elle offre :

- **Occupancy** : cellules observées libres, occupées ou inconnues;
- **RGB-D BEV** : couleur moyenne des points reprojetés dans les cellules;
- **GT reference** : géométrie MuJoCo explicitement activée à titre diagnostique.

La pose et le cap robot sont issus de `/status` (`map -> pelvis`), non d’une position supposée. Le canvas convertit XY map→pixels; la couche raster inverse les lignes Y pour afficher +Y vers le haut. L’inconnu reste visuellement distinct et le UI affiche un avertissement quand aucune cellule n’est classifiée, quand la TF manque ou quand les données sont périmées.

La couche BEV actuelle vient des points 3D de depth reprojetés; elle n’est pas dérivée du mesh TSDF reconstruit après le scan. La ground truth et la grille live sont deux sources séparées.

## Commandes clavier

La page envoie les commandes à 10 Hz via `POST /drive` : `Z`/flèche haut avance, `S`/bas recule, `Q`/gauche tourne à gauche, `D`/droite tourne à droite. Valeurs nominales dans le JS : `vx=0.3 m/s`, `wz=0.5 rad/s`; touche relâchée ou perte de focus publie zéro. Le mode Precision multiplie les commandes par 0,3 et est marqué provisoire.

Le chemin est :

```text
clavier navigateur → POST /drive → /cmd_vel_manual
  → M4CmdBridge mailbox manuelle → contrôleur locomotion à 50 Hz
```

Une commande manuelle non nulle interrompt la priorité autonome; le contrôleur prend la voie manuelle si la manette est absente/neutre. La manette native conserve la priorité. Les limitations/clamps effectifs sont à vérifier dans le statut M4; le navigateur n’est pas le contrôleur robot.

## Mission scan objet

1. Un clic opérateur crée la pose et le rayon de sélection; la ground truth n’est pas substituée à ce clic.
2. `operator_ui.handle_scan()` envoie le goal `ScanObject` sur `/scan_object`.
3. La façade de `m5_mission_node` vérifie capteurs/M4 et relaie le goal vers `/scan_object_exec`.
4. La FSM progresse de `IDLE` vers initialisation, mapping, planification, navigation, stabilisation, capture, intégration et contrôle qualité.
5. `scan_manager` planifie les vues, commande `/cmd_vel`, exige stabilité + `LocoGate`, publie `/scan/view_event`, capture les images et enregistre un bag MCAP.
6. Après un résultat scan positif, M5 lance `python -m g1_recon.reconstruct <bag> --pose-source tf`. Un succès final exige le répertoire de reconstruction, pas seulement le processus démarré.

L’arrêt sûr d’une mission passe par `/g1_pipeline/mission_cmd` (`safe_stop`) ou l’estop UI, l’annulation du goal et la stratégie de stance du contrôleur. Vérifier la concordance réelle entre délai `safe_stop` et watchdog M4 : dans le code, l’attente de fin par défaut est 1 s + 2 s, tandis que le script configure un timeout watchdog de 5 s; les commentaires historiques ne remplacent pas un test de ce chemin sur la configuration effective.

## Arrêt du système

[`../../scripts/stop_g1_scanner.sh`](../../scripts/stop_g1_scanner.sh) vérifie que le conteneur porte le label de cette worktree (ou correspond exactement au montage legacy), demande `safe_stop`, arrête UI/M5/scan manager dans le conteneur, puis stoppe et supprime uniquement `g1_scanner`. Le script de démarrage ne crée pas de volume Docker nommé; bags/logs se trouvent sous la worktree montée. Les processus M3/M4 s’arrêtent avec le conteneur.

## Journaux

Dans le conteneur intégré :

- `/tmp/g1_sim.log` : simulateur, M3, M4, policy, mains et Leap;
- `/tmp/g1_scanmgr.log` : capture/planification;
- `/tmp/g1_mission.log` : FSM, capteurs, résultat et reconstruction;
- `/tmp/g1_ui.log` : serveur HTTP/perception;
- `/tmp/g1_scanner_ros_ws/log/` : logs colcon;
- `integration/scanner/data/logs/` : recorder et journaux durables;
- `integration/scanner/data/bags/` et `data/reconstructions/` : données de scan et livrables.

Commandes de lecture : `docker exec g1_scanner sh -c 'tail -n 100 /tmp/g1_*.log'`, puis `curl -i http://127.0.0.1:8090/status` et `curl -i http://127.0.0.1:8090/environment/map`.

