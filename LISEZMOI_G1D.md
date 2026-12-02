# Manipulation — Unitree G1-D + Dex2/5

Cette version ajoute une configuration G1-D de simulation. Le robot bipède original, ses scènes, ses contrôleurs et ses politiques ONNX restent disponibles. Aucun changement de commande du robot réel (`deploy_real`). Les modèles et maillages proviennent des archives Unitree fournies (licence BSD-3 conservée).

## Démarrage (Windows / ROS 2 Jazzy / Pixi)

Dans votre environnement Python 3.12 ROS 2 déjà fonctionnel (par exemple `pixi_ros2_jazzy`), à la racine extraite :

```powershell
python -m pip install -r requirements-g1d.txt
cd deploy\deploy_mujoco
python run_sim.py --robot g1d --only locomotion --scene flat
```

Il est recommandé de garder la version MuJoCo déjà utilisée par le projet original (la scène métro dépend de ses fonctionnalités XML). L'environnement ROS doit fournir `rclpy` et `geometry_msgs` pour les modes mains. Le SDK Leap n'est requis que sur le PC capteur. Pour vérifier le chargement avant la fenêtre :

```powershell
python run_sim.py --only locomotion --scene flat --headless --seconds 5
python tests/test_g1d_runtime.py --scene flat
python run_sim.py --only locomotion --scene metro --headless --seconds 5
```

Les tests MuJoCo ci-dessus restent à exécuter sur votre PC : l'environnement de livraison ne dispose pas de MuJoCo et ne pouvait pas l'installer. Commencer sur sol plat, puis scène métro. Le test d'acceptation doit signaler toute traction insuffisante, instabilité ou erreur IK. `--headless` est un test sans manette ni ROS ; il ne valide pas les entrées interactives.

## Lancement et modes

```powershell
python run_sim.py --only all                       # G1-D, scène métro par défaut
python run_sim.py --only hands                     # bras + doigts, base freinée
python run_sim.py --only locomotion                # roues et hauteur, bras en posture initiale
python run_sim.py --only hands --scene flat --no-pad
python run_sim.py --robot original --only all      # bipède G1/Dex3-1 historique
python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion  # ancien appel conservé
```

G1-D : aucune politique ONNX ni dépendance Torch. `--only hands` commande les roues à vitesse nulle par frein moteur (pas de soudure au sol). `--only all` permet de conduire pendant la manipulation. Réglage de hauteur disponible dans tous les modes. Les options historiques du bipède restent documentées dans `LISEZMOI.md`. Le fichier `configs/g1d_dex2_5.yaml` rassemble les gains, positions initiales, axes SDL et limites opérationnelles. Ne pas réutiliser un `PAD_CONFIG` ou `PAD_SCENE` de l'ancien robot dans le nouveau mode.

| Entrée | Action G1-D |
|---|---|
| Stick gauche vertical | Avancer/reculer (pas de translation latérale) |
| Stick droit horizontal | Rotation de la base |
| A | Arrêt moteur (vitesse cible nulle) |
| Start | Quitter |
| LB/RB ou D-pad haut/bas | Abaisser/lever la colonne |
| Flèches haut/bas du clavier | Hauteur ±20 mm |
| N | Recalage relatif des poignets à la prochaine mesure fraîche |
| W | Activer/désactiver l'IK des bras (doigts restent actifs) |
| O/F | Calibration doigts ouverts/fermés après 3 secondes |

Le mapping SDL peut changer sous Windows : `python dev/joystick_discover.py` permet de retrouver les indices ; modifier `pad` dans le YAML. Si manette absente ou débranchée, commande roues nulle. Pas de franchissement d'escaliers par politique RL : le G1-D est une base différentielle.

## Leap Motion sur un second ordinateur

Le PC A porte le capteur et lance uniquement `leap_ros_publisher.py`. Le PC B porte MuJoCo et reçoit les messages. Les deux utilisent ROS 2 Jazzy avec une implémentation DDS compatible (p. ex. Fast DDS), sur le même LAN. Pas de transfert USB ni SDK Leap sur B.

Dans les deux PowerShell, après activation des environnements ROS :

```powershell
$env:ROS_DOMAIN_ID="42"
Remove-Item Env:ROS_LOCALHOST_ONLY -ErrorAction SilentlyContinue
$env:ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET"
```

Si la découverte multicast échoue, vérifier réseau privé/pare-feu, isolation Wi-Fi, VPN et adresses IP avec `ipconfig`. Sous Jazzy/DDS, on peut configurer un pair explicite : sur A, `$env:ROS_STATIC_PEERS="192.168.1.20"` (IP réelle de B) ; sur B, `$env:ROS_STATIC_PEERS="192.168.1.10"` (IP réelle de A). Ne pas utiliser ces IP d'exemple telles quelles. Autoriser les applications ROS/DDS dans le pare-feu du réseau privé sans désactiver le pare-feu global. Redémarrer le daemon CLI si changement de domaine (`ros2 daemon stop`).

PC A (capteur détecté dans Ultraleap Tracking) :

```powershell
cd deploy\deploy_mujoco
python leap_ros_publisher.py
```

PC B :

```powershell
ros2 topic list
ros2 topic hz /leap_motion/left/wrist_pose
ros2 topic echo /leap_motion/left/fingers --once
python run_sim.py --only all --scene flat
```

Les quatre topics sont inchangés : `/leap_motion/{left,right}/wrist_pose` (PoseStamped, `leap_motion`) et `/leap_motion/{left,right}/fingers` (PoseArray, 5 poses pouce/index/majeur/annulaire/auriculaire). Positions du poignet en mètres dans le repère capteur, positions des doigts locales au poignet, orientations distales dans le repère capteur (contrat du publisher original). Souscription best-effort compatible avec le publisher reliable historique. Les messages des deux flux sont appariés par proximité temporelle et leur fraîcheur est contrôlée par horloge monotone de réception. Le publisher ne répète plus indéfiniment une dernière mesure. En cas de perte, la consigne est maintenue et la référence du bras recalée à la reprise. La qualité de tracking et le transport DDS doivent être validés sur les deux ordinateurs.

Référence ROS 2 : https://docs.ros.org/en/jazzy/Tutorials/Advanced/Improved-Dynamic-Discovery.html

## Modèle et décisions d'intégration

- `scene/assets/g1d/g1/` : URDF G1-D Dex1/1 et maillages officiels ; `dex/` : URDF mains G1 5010 et leurs maillages officiels. `g1d_dex2_5.urdf` : assemblage, remplacement de chaque poignet yaw par la version propre à la main, sans dupliquer l'articulation G1-D. Transformation fixe poignet/paume officielle `(0.0415,0,0)` m, RPY nul.
- `scene/build_g1d.py` : régénération URDF, MJCF sol plat, MJCF métro et manifeste JSON. `python scene/build_g1d.py`. Conserve inerties, masses, axes, origines, primitives de collision officielles, maillages et limites. Rotation RPY URDF convertie en quaternion wxyz. Racine AGV flottante et collisions visuelles séparées. Exclusions des liens de même grappe rigide et grappes adjacentes, plus logement AGV/roulettes ; aucun masquage global des collisions robot/environnement. Les maillages collision sont traités comme enveloppes convexes dans MuJoCo ; ce n'est pas une représentation exacte des creux.
- 58 liens, 48 articulations internes (40 motorisées, 8 passives) et une racine flottante ; 20 articulations doigts, 14 bras, 10 roues/roulettes, 2 levage, 2 torse. L'URDF n'impose pas de couplage mimic ; 20 moteurs simulés indépendants, limites effort URDF, pas d'affirmation sur l'électronique réelle Dex2/5.
- Roues motrices continues : axe gauche -Y, droite +Y ; rayon calculé du STL 0,085 m, voie issue URDF 0,4062 m. Cible différentielle `qdot_L=-(v-w*b/2)/r`, `qdot_R=(v+w*b/2)/r`, effort ±8 N·m par roue. Les roulettes orientables et leurs roues restent passives.
- Levage `LZ_mt_Joint`, `LZ_it_Joint` : axe +Z, 0–0,21 m chaque, 500 N et 0,05 m/s chacun. Course cumulée géométrique de 0,42 m (pas une hauteur absolue garantie par le constructeur). Répartition égale, commande rampée. `Yaw_Joint` est autour de Y malgré son nom ; `torso_Joint` autour de Z. Les deux sont maintenus à zéro par PD.
- IK : paumes `left_palm`/`right_palm`, référence relative au torse au premier tracking valide/N, transformation Leap desktop vers robot `(-z,-x,y)`. Jacobien six dimensions sur sept articulations, moindres carrés amortis, limites articulaires et vitesse des consignes. Pas de garantie de convergence hors espace atteignable ni de planification de trajectoire anticollision. Les gains sont des réglages de simulation à valider.
- Retargeting : cinq mesures indépendantes, deux joints par doigt. Signes opposés gauche/droite et pouce/autres doigts respectés. La fermeture simultanée aux deux butées de chaque doigt crée des intersections paume/phalanges dans le contrôle convex-hull. Pour éviter ces poses dans les cas testés, `finger_closure_fraction` vaut 0,65 de la plage de chaque articulation, sans modifier les limites mécaniques du modèle. La calibration physique du couplage et la préhension restent à valider ; les collisions sont actives.
- Les roues arrière des roulettes descendent d'environ 5,22 mm plus bas que les roues motrices au repos d'après les STL et origines URDF ; risque de décharge des roues motrices en simulation rigide. Aucun changement arbitraire de géométrie n'a été appliqué : valider appui, traction et réglage contact sur sol plat. Les contrôleurs ne téléportent pas la base.

## Tests et limites

Effectués : génération des XML et URDF, tests unitaires statiques (`python tests/test_g1d_static.py`, 8/8), syntaxe Python, références de maillages et textures, graphe, transformations, actionneurs, plages et signes ; calculs différentiels et IK DLS synthétique. Vérification géométrique indépendante SciPy (`python tests/check_g1d_collision.py --operational --curl 1` ; SciPy facultatif) : aucune intersection non exclue détectée aux poses initiales ouvertes, levage 0/0,20/0,42 m, fermeture simultanée opérationnelle 65 % aux trois hauteurs. Test de butées à 100 % : intersections détectées. Pas une preuve sur tout l'espace articulaire. Pour les vérifications, on approxime les collisions par enveloppes convexes et cylindres discrétisés, sans dynamique, sol ni scène métro.

Non effectués : compilation effective `MjModel.from_xml_path`, intégration temporelle, stabilité/traction, comportement IK complet sur modèle MuJoCo, manette Xbox physique, Leap physique, DDS entre deux PC, performance de la scène métro, régression d'exécution de l'ancien robot. MuJoCo et ROS 2 non disponibles dans l'environnement de livraison ; installation MuJoCo échouée faute de réseau. Le test d'acceptation `tests/test_g1d_runtime.py` est fourni à cet effet. Cette version est un portage de simulation, non un logiciel validé sur le robot physique.

Référence modèle MJCF : https://mujoco.readthedocs.io/en/latest/XMLreference.html
