# Test poignets + pinces Dex1 du G1-D au Leap Motion

But : essayer les **poignets** (roll, pitch, yaw) et les **pinces Dex1-1** du G1-D en suivant les mains de
l'opérateur au Leap Motion, **avant-bras à l'horizontale** pour laisser aux poignets toute leur course.
Les bras ne sont pas téléopérés : ils tiennent une posture fixe.

```
PC capteur : Leap ──ROS 2 (domaine 42)──▶ PC opérateur : téléop ──▶ pont ──rt/lowcmd (DDS, domaine 0)──▶ G1-D
                                                                    ◀──rt/lowstate───────────────────────┘
```

Le **pont** (`pont.py`) est le seul écrivain des moteurs. Le même pont sert les trois modes ; seul le
transport change :

| Mode | Transport | Ce qui est vérifié |
|---|---|---|
| `--mode sim` | MuJoCo dans le processus (`sim_mujoco.py`) | logique complète, Windows compris |
| `--mode sim-dds` | vrais topics DDS vers `python -m g1d_mains.simulateur_dds` (domaine 1, `lo`) | + SDK Unitree, CRC, DDS (Linux) |
| `--mode reel` | vrais topics DDS vers le G1-D (domaine 0) | dry-run sauf `--envoyer` |

## Installation

```bash
pip install numpy pyyaml mujoco pytest              # mujoco : modes sim seulement
# ROS 2 (rclpy, geometry_msgs) : par l'installation ROS, puis `source /opt/ros/<distro>/setup.bash`
# Modes sim-dds et reel (Linux) :
git clone https://github.com/unitreerobotics/unitree_sdk2_python && pip install -e unitree_sdk2_python
```

Avec ROS et le SDK Unitree dans le même processus, préférer `export RMW_IMPLEMENTATION=rmw_fastrtps_cpp`
(le SDK embarque son propre CycloneDDS).

## Utilisation (depuis `deploy/`)

```bash
# 1. Autotest sans Leap ni robot : mains synthétiques, perte de main, bilan chiffré, code de sortie
python -m g1d_mains --mode sim --source synthetique --headless --duree 30 --verifier

# 2. Simulation avec le Leap (PC capteur : python deploy_mujoco/leap_ros_publisher.py, ROS_DOMAIN_ID=42)
python -m g1d_mains --mode sim

# 3. Chaîne DDS complète, sans robot (Linux)
python -m g1d_mains.simulateur_dds                     # terminal 1
python -m g1d_mains --mode sim-dds --envoyer           # terminal 2

# 4. Robot : d'abord le dry-run (lit rt/lowstate, calcule, affiche, NE PUBLIE RIEN)
python -m g1d_mains --mode reel --interface <interface donnée par le mentor>
# 5. Puis, mentor à l'arrêt d'urgence : publication, après deux confirmations au clavier.
#    Premier mouvement : un seul poignet, un seul axe, petite amplitude.
python -m g1d_mains --mode reel --interface <interface> --envoyer --cotes left --organes roll --echelle-amplitude 0.3
#    Ensuite seulement, élargir (--organes roll,pitch,yaw,pince ; --cotes left,right ; --echelle-amplitude 1)
```

`--sans-posture` garde les bras sur leur pose mesurée (bras pendants) : à utiliser si l'équipe du robot préfère
ne pas lever les avant-bras pour le premier essai.

### Contre le simulateur officiel `unitree_mujoco` (G1 à jambes, pas de G1-D)

```bash
git clone https://github.com/unitreerobotics/unitree_mujoco && cd unitree_mujoco/simulate_python
# config.py : ROBOT = "g1" ; ROBOT_SCENE = "../unitree_robots/g1/scene_29dof.xml" ; DOMAIN_ID = 1 ;
#             INTERFACE = "lo" ; USE_JOYSTICK = 0 ; ENABLE_ELASTIC_BAND = True
python3 unitree_mujoco.py                                                    # terminal 1
cd deploy && python -m g1d_mains --mode sim-dds --source synthetique --envoyer --duree 30   # terminal 2
```

Ce simulateur n'a que le G1 à jambes (29 moteurs) : pas de pinces (emplacements 31/33 lus à 0, commandes sans
effet), et les emplacements que le pont laisse en mode 0 (jambes 0-11, taille 13-14) y sont des moteurs réels,
donc mous (`unitree_mujoco` applique `kp`/`kd` sans regarder `mode`) : la bande élastique tient le bassin, le
tronc peut s'incliner. Il vérifie le protocole (lecture, recopie de la mesure, cadence, poignets 19-21 / 26-28),
pas le G1-D. Pour le G1-D avec ses pinces : `python -m g1d_mains.simulateur_dds` (même domaine, même interface).

### Toutes les preuves d'un coup (Linux, sans robot)

```bash
cd deploy && bash g1d_mains/outils/preuves.sh     # écrit g1d_mains/PREUVES-<date>.txt, commandes et sorties
```

Commandes pendant l'essai (texte + Entrée, ou touches dans la fenêtre MuJoCo) : `n` recentrer les poignets
sur la main actuelle (le poignet rejoint le milieu de course à 1 rad/s au plus), `o` / `f` calibrer la pince
main ouverte / fermée (capture après 3 s), `q` quitter.

## Déroulé, et comportement en cas de panne

1. **Armement** : attend `rt/lowstate` (3 s, sinon arrêt sans rien publier), refuse une mesure hors bornes,
   copie dans le message les **35** positions mesurées, `mode_machine`, et les gains par classe de moteur.
   Emplacements absents du G1-D ou pilotés ailleurs (0-11, 13, 14, 29, 30, 32, 34) : `mode = 0`, `kp = kd = 0`.
2. **Confirmation 1** (réel) : publier en tenant la pose mesurée. Fil dédié, 250 Hz.
3. **Confirmation 2** (réel) : mise en posture à 0,3 rad/s : coudes à 0 rad (avant-bras horizontaux),
   épaules à 0 sauf un léger écart (roll ±0,15 rad), poignets au milieu de leur course.
4. **Téléop** : poignet = référence + rotation relative de la main depuis son neutre (bornée à ±0,85 /
   ±0,75 / ±0,75 rad, filtrée, **1 rad/s au plus**) ; pince = `5,2 × (1 − fermeture)` rad, 2 rad/s au plus.
5. **Sortie** (`q`, fin de `--duree`, Ctrl-C ou exception) : poignets et pinces, puis bras, reviennent
   lentement à la pose de départ mesurée, **puis** la publication s'arrête. Le plus grand écart observé
   entre deux publications est affiché.

| Panne | Comportement |
|---|---|
| Leap muet / main sortie du champ (> 0,3 s) | poignet et pince tiennent leur dernière cible ; message « main PERDUE » |
| Retour de la main | message « main VUE » ; neutre recapté, référence = consigne publiée : **aucun saut** |
| `rt/lowstate` muet (> 0,5 s) | le pont tient la dernière consigne publiée ; message, puis « revenu » |
| `rt/lowstate` muet au départ | arrêt, rien n'a été publié |
| Exception dans le fil de publication | écrite (trace), comptée ; le fil continue de publier la dernière consigne |
| Exception ailleurs, Ctrl-C | retour lent à la pose de départ, puis arrêt de la publication |
| Arrêt brutal du processus (kill, coupure) | **non rattrapable** : le robot relâche les moteurs après ~300 ms, les avant-bras retombent. Mentor à l'arrêt d'urgence, espace dégagé devant le robot |
| Pince qui serre un objet > 20 s | effort réduit (consigne remontée à mesure − 0,06 rad) |
| Pince ≥ 60 °C / ≥ 70 °C | alerte / plus d'effort de serrage (ouvrir reste possible). Seuils à valider |

## Sécurités du pont (`pont.py`, `slots.py`)

- Un seul propriétaire par moteur : la téléop ne peut viser que 19-21, 26-28, 31, 33 (sinon `ValueError`) ;
  les bras ne bougent que par la posture ; le lacet de taille (12) est tenu sur sa mesure.
- Cibles bornées (poignets ±1,9 / ±1,5 / ±1,5 rad, pinces 0 à 5,2 rad) ; consigne publiée avancée à vitesse
  bornée par le temps réellement écoulé (un rattrapage en rafale n'accélère pas le robot).
- Consigne gardée près de la mesure : poignets ±0,5 rad, pinces ±0,18 rad (comme xr_teleoperate d'Unitree).
- Pas de touche d'inversion de pince ni de signe d'axe : les signes sont dans le YAML, figés pendant l'essai.
- Le pont ne fait jamais `ReleaseMode`. Par défaut il n'envoie aucune requête aux services du robot ; avec
  `--interroger-services`, il interroge le sélecteur de modes en lecture seule et refuse de démarrer si un
  service pilote les moteurs (à n'utiliser qu'avec l'accord de l'équipe du robot).

## Réglages

Tous dans `config_g1d_mains.yaml` (un seul endroit). Les constantes matérielles (emplacements, gains moteur,
butées) sont dans `slots.py`, avec leurs sources.

## Caméras : tête et poignets (lecture seule)

Une fenêtre affiche la caméra de tête en haut et les deux caméras de poignet en dessous, avec leur cadence
et un avertissement « PAS D'IMAGE » / « IMAGE FIGEE » au-delà d'1 s sans image. Elle tourne dans **son propre
processus** et ne fait que recevoir : elle ne peut ni ralentir le fil qui publie `rt/lowcmd`, ni faire bouger le
robot. `q` ou Échap ferment la fenêtre ; la téléop continue.

Le G1-D diffuse ses caméras par le service d'images d'Unitree, **teleimager** (celui de xr_teleoperate), qui
tourne sur son ordinateur de développement PC2 (`192.168.123.164` par défaut) : config demandée sur le port
60000, puis une image JPEG par message ZMQ (tête 55555, poignet gauche 55556, poignet droit 55557 par défaut).
**Ce service doit être lancé par l'équipe du robot** : nous ne nous connectons pas au PC2.

```bash
# Au robot, avec la téléop (une seule commande) :
python -m g1d_mains --mode reel --interface <interface> --cameras
# ou seule, dans un autre terminal :
python -m g1d_mains.cameras                          # --hote <adresse> si le service est ailleurs

# Sans robot : mire de test, ou vues MuJoCo
python -m g1d_mains.serveur_cameras                  # terminal 1 : mire animée sur 127.0.0.1
python -m g1d_mains.cameras --hote 127.0.0.1         # terminal 2
python -m g1d_mains --mode sim --cameras             # simulation : caméras rendues par MuJoCo
python -m g1d_mains.simulateur_dds --cameras         # sim-dds : puis python -m g1d_mains --mode sim-dds --cameras
```

En simulation, les caméras sont posées dans le MJCF (section `cameras.sim.montages` du YAML) : tête au
montage de la D435 de l'URDF G1 officiel, poignets sur les liens caméra de l'URDF G1-D. Positions approchées.
Sous Linux sans écran, le rendu demande `export MUJOCO_GL=egl`.

## Travailler sous Windows, tester sous Ubuntu

Windows sert à modifier le code et à lancer ce qui ne demande pas DDS ; Ubuntu sert au test complet
(`sim-dds`, robot). Le code passe de l'un à l'autre par git, sur une branche de travail (`g1d-mains`).

- Fins de ligne : `.gitattributes` force LF pour ce dossier et les scripts `.sh` (un `.sh` en CRLF casse sous
  Ubuntu). Sous Windows, régler une fois `git config --global core.autocrlf false`.
- Windows : `pip install -r g1d_mains/requirements-windows.txt` (Python 3.10 à 3.12), puis avant chaque push,
  depuis `deploy\` : `powershell -ExecutionPolicy Bypass -File g1d_mains\outils\verifier_windows.ps1`.
- Ubuntu : `git pull`, puis `bash g1d_mains/outils/preuves.sh`.

## Tests

```bash
cd deploy
python -m pytest g1d_mains/tests                    # tests (ceux de MuJoCo sont ignorés sans MuJoCo)
python -B -m g1d_mains.outils.verifier_mutations    # casse 13 lignes de sécurité : chaque fois un test doit rougir
python -m g1d_mains.outils.inclinaison_avant_bras   # avant-bras horizontal à coude = 0 rad (URDF)
```
