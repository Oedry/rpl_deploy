# g1_rgbd — Perception RGB-D de la caméra de tête du G1-D

Module Python autonome (séparé du SDK C++ et des exemples de téléopération) pour recevoir
la caméra de tête du G1-D (**RealSense D435i**) et en faire un nuage de points 3D.

## Principe

```text
G1-D ── D435i ── service caméra déjà présent sur le robot ── 192.168.123.164
                                                              │            │
                                                        port 55555    port 55565
                                                           RGB JPEG     Depth PNG 16 bits
                                                              │            │
                                                              └─────┬──────┘
                                                                  ZeroMQ (SUB)
                                                                  PC local
                                                                  Python + Open3D
                                                                  nuage 3D
```

- **TeleImager est volontairement arrêté sur le robot** : ne pas le relancer, ne rien
  installer sur le robot, ne pas utiliser SSH. On s'abonne simplement aux flux réseau.
- RGB : `tcp://192.168.123.164:55555`, JPEG **848 x 480**.
- Depth : `tcp://192.168.123.164:55565`, PNG **16 bits**, **848 x 480**, alignée sur la
  couleur, chaque pixel = distance en **millimètres** (`0` = pas de mesure).
- Cadence observée : ~3 à 4 images/s. RGB et depth arrivent sur deux flux séparés et
  peuvent avoir une image d'écart.

## Deux sources possibles pour la caméra

### 1. Flux ZeroMQ du robot (RGB **et** profondeur) — `camera_tete_g1d.py`

Source nominale (ports 55555/55565). **Actuellement en panne côté robot** :
personne n'écoute sur ces ports (testé : `Connection refused` sur tous les hôtes
192.168.123.x), le service caméra ZMQ du robot est donc arrêté ou non démarré.

### 2. Service `videohub` du robot via DDS (couleur seule) — `camera_tete_g1d_dds.py`

Le robot publie sa caméra frontale sur le bus DDS (domaine 0) : le service
`videohub` répond aux requêtes API 1001 (`GetImageSample`) sur
`rt/api/videohub/request` et renvoie un JPEG **1920 x 1080** (~125-200 Ko).
Il existe aussi le topic `rt/frontvideostream`
(`unitree_go::msg::dds_::Go2FrontVideoData_`, JPEG 720p/360p/180p), annoncé mais
inactif tant qu'aucun client ne demande de flux. Le serveur web du port 80 de
192.168.123.164 ne sert que la page nginx par défaut ; la signalisation vidéo
(WebRTC) passe par un WebSocket sur 192.168.123.161:8765.

Cette voie **ne fournit pas la profondeur** : tant que le service ZMQ n'est pas
relancé côté robot, `rgbd_pointcloud.py` n'a pas de profondeur.

```bash
python3 g1_rgbd/camera_tete_g1d_dds.py --interface enx9cbf0d0140ef
python3 g1_rgbd/camera_tete_g1d_dds.py --save g1_rgbd/data/frame_dds.jpg --max-frames 1
```

## Installation

```bash
cd ~/unitree_sdk2
python3 -m venv g1_rgbd/.venv
source g1_rgbd/.venv/bin/activate
pip install -r g1_rgbd/requirements.txt
```

## Utilisation

Réception RGB + profondeur (fenêtre couleur + profondeur, `q` pour quitter, ou mode sans fenêtre) :

```bash
python3 g1_rgbd/camera_tete_g1d.py
python3 g1_rgbd/camera_tete_g1d.py --sans-fenetre   # cadence + point 3D au centre seulement
```

Nuage de points 3D (enregistre `g1_rgbd/data/cloud.ply`, affiche la cadence et le nombre de points) :

```bash
python3 g1_rgbd/rgbd_pointcloud.py                          # sauvegarde dans data/cloud.ply
python3 g1_rgbd/rgbd_pointcloud.py --visualiser             # + fenêtre 3D Open3D
python3 g1_rgbd/rgbd_pointcloud.py --save g1_rgbd/data/ma_capture.ply --max-frames 50
```

## Intrinsèques (848 x 480, sans distorsion)

```text
fx = 607.76   fy = 607.36   cx = 429.70   cy = 244.42
z = depth_mm / 1000
x = (u - cx) * z / fx
y = (v - cy) * z / fy
```

Repère caméra : x à droite, y en bas, z devant.

## Règle de sécurité

Ne **jamais** ouvrir de fenêtre (`cv2.imshow`, fenêtre Open3D) dans le programme qui
commande le robot : la fenêtre peut figer le programme, le robot cesse de recevoir des
ordres et ses bras tombent au bout de 0,3 s. Toute visualisation se fait dans ces
programmes de perception dédiés.

## Dépannage « Aucune image depuis 2 s »

1. `ping 192.168.123.164` répond ;
2. le PC a bien l'adresse IP attendue (`ip addr`) ;
3. le robot est allumé depuis plus d'une minute (le service caméra démarre avec lui).

Rien à lancer sur le robot.

## Fichiers

```text
g1_rgbd/
├── README.md               ce document
├── requirements.txt        pyzmq, opencv-python, numpy, open3d
├── camera_tete_g1d.py      acquisition ZeroMQ (abonner, lire, point_3d)
├── rgbd_pointcloud.py      frame RGB-D -> nuage Open3D -> .ply
└── data/                   sorties (.ply), non versionnées sauf .gitkeep
```
