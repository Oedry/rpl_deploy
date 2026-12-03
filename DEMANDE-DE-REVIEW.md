# Demande de review : code destiné au G1-D

> ⚠ **Reste à compléter avant l'envoi** (puis supprimer cet encadré) :
> 1. les champs `À REMPLIR` (système Ubuntu, commit) ;
> 2. sous Ubuntu : `cd deploy && bash g1d_mains/outils/preuves.sh`, puis recopier les sorties dans la section
>    « Sur le PC Ubuntu » et mettre à jour « Ce qui n'a PAS été testé » ;
> 3. `pip freeze > deploy/g1d_mains/requirements.txt` sur ce PC ;
> 4. commit, tag `review-v2`, push du tag, mail.

## Équipe

- Nom de l'équipe : French Penguins
- Membres (nom et compte GitHub) :
  - Gabriel Chaillet — `Zircodymium`
  - Théo Pernet — `letheodufutur`
  - Daniel Tessier — `Oedry`
- Contact pendant le hackathon : Théo Pernet — theo.pernet@utbm.fr

## Rendu

- Dépôt : https://github.com/Oedry/rpl_deploy (branche `g1d-mains`)
- Tag de la version : `review-v2`
- Commit (`git rev-parse HEAD`) : À REMPLIR — dernier commit de code avant celui qui complète cette demande.
  À ce jour, le code est au commit `4a7f5c8` de `g1d-mains` ; il changera avec les commits de preuves.
- Version précédente relue, et ce qui a changé depuis :
  - `review-v1` = commit `818edb0` (branche `Dex1`), note 6/20, NO-GO.
  - Nouveau dossier `deploy/g1d_mains/` : pont `rt/lowcmd` séparé (`pont.py`), seul écrivain des moteurs, sur le
    modèle de votre annexe et de `exemple_pont_g1d.py` ; un seul contrôleur Leap (`sources.py` + `teleop.py`) ;
    dry-run par défaut ; départ depuis `rt/lowstate` ; poignets relatifs à 1 rad/s ; pince `5,2 × (1 − f)`.
  - Supprimés : `controllers/hands_leap.py`, `controllers/g1d_leap.py`, `run_g1d_lift_stable.py`,
    `LISEZMOI_V4…V8.txt`, le code mort de `controllers/g1d.py`. `run_g1d.py` ne fait plus de Leap.
  - `leap_ros_publisher.py` : n'envoie plus que les trames nouvelles, horodatées à la capture ; plus de `pinch_gap`.
  - Docs : options supprimées retirées (`02_COMMANDES.md`…), avertissement « ne pas lancer `deploy_real.py` sur
    le G1-D » en tête de `README.md` et de `deploy/deploy_real/README.md`.
  - Correspondance critique → correction → test : `deploy/g1d_mains/CONTEXTE_POUR_IA.md` §7.
  - Non inclus : le commit `4698ae4` poussé depuis sur `Dex1` (`manip_bras.py`, `run_g1d.py`) : code des bras et
    simulation de la base, hors du périmètre de cette demande et jamais exécuté par les commandes ci-dessous.

## Ce que fait le code sur le robot

- En une phrase : il lève lentement les avant-bras à l'horizontale (coudes à 0 rad), puis fait suivre aux
  poignets (roll, pitch, yaw) la rotation des mains de l'opérateur et aux pinces Dex1 leur fermeture, mesurées
  au Leap Motion, puis ramène tout à la pose de départ mesurée avant d'arrêter de publier.
- Organes commandés :
  - [x] poignets (19-21, 26-28) : téléopérés
  - [x] pinces (31, 33) : téléopérées
  - [x] épaules et coudes (15-18, 22-25) : **posture fixe seulement** (montée à 0,3 rad/s au début, retour à la
    pose mesurée à la fin), jamais téléopérés. **Écart assumé avec votre conseil « bras pendants »** : l'essai
    demande les avant-bras horizontaux. Option `--sans-posture` : bras tenus sur leur pose mesurée, si vous
    préférez ne pas les lever pour le premier essai.
  - [x] torse : **lacet (12) tenu sur sa position mesurée** (kp 180, kd 2,6), jamais déplacé. Tangage (13, 14) :
    mode 0, non commandé (voir « Points à confirmer »).
  - [ ] colonne : non
  - [ ] châssis : non
- Messages DDS lus et publiés, et à quelle fréquence :
  - lu : `rt/lowstate` (`unitree_hg LowState_`), à la cadence du robot ;
  - publié : `rt/lowcmd` (`unitree_hg LowCmd_`), **250 Hz**, depuis un fil dédié ;
  - rien d'autre par défaut. Avec l'option `--interroger-services` (désactivée par défaut) : une requête
    `CheckMode` en lecture seule au sélecteur de modes, jamais `ReleaseMode`.
  - côté Leap (ROS 2, `ROS_DOMAIN_ID=42`, PC capteur → notre PC) : `/leap_motion/{left,right}/{wrist_pose,fingers}`.
  - avec l'option `--cameras` seulement (désactivée par défaut) : **réception** des images du service d'images
    d'Unitree (teleimager) sur le PC2, `192.168.123.164` : requête de config sur le port 60000, puis abonnement
    ZMQ aux ports 55555 (tête), 55556 et 55557 (poignets). Aucun message DDS ; processus séparé du pont.
    Ce service doit être lancé de votre côté : à valider avec vous.
- Vitesse maximale envoyée, par articulation :

  | Articulations | Vitesse max de la consigne publiée | Où |
  |---|---|---|
  | poignets 19-21, 26-28 | 1,0 rad/s | `deploy/g1d_mains/slots.py:81` |
  | pinces 31, 33 | 2,0 rad/s (angle moteur) | `deploy/g1d_mains/slots.py:85` |
  | épaules et coudes 15-18, 22-25 | 0,3 rad/s | `deploy/g1d_mains/config_g1d_mains.yaml:25`, `pont.py:66-67` |
  | torse 12 | 0 (consigne fixe = mesure) | `deploy/g1d_mains/pont.py:139-142` |
  | colonne, châssis | non commandés | — |

## Comment le lancer

Depuis le dossier `deploy/` du dépôt, ROS 2 sourcé, `export ROS_DOMAIN_ID=42`, et sur le PC capteur
`python deploy_mujoco/leap_ros_publisher.py`.

- Commande exacte en **dry-run** :
  `python -m g1d_mains --mode reel --interface <interface>`
- Commande exacte pour envoyer au robot (deux confirmations au clavier : publication, puis montée des avant-bras) :
  1. premier mouvement, un seul poignet, un seul axe, petite amplitude :
     `python -m g1d_mains --mode reel --interface <interface> --envoyer --cotes left --organes roll --echelle-amplitude 0.3`
  2. puis, si tout va bien : `python -m g1d_mains --mode reel --interface <interface> --envoyer`
- Dépendances : `deploy/g1d_mains/requirements.txt` (versions figées ; À REMPLACER par `pip freeze` du PC de test).
  SDK : `unitree_sdk2_python` figé au commit `814556d`, `cyclonedds==0.10.2`.
- Système testé :
  - PC Ubuntu du passage : À REMPLIR (`lsb_release -ds`, `python3 --version`), avec `preuves.sh` ;
  - machine de développement : Linux x86_64, Python 3.13, sans MuJoCo ni SDK Unitree (voir plus bas).

## Fichiers à relire

Liste exhaustive des fichiers exécutés par les deux commandes ci-dessus :

- `deploy/g1d_mains/__init__.py`
- `deploy/g1d_mains/__main__.py` (la classe `Verificateur` n'y sert qu'en simulation : `--verifier` est refusé en `reel`)
- `deploy/g1d_mains/config.py`
- `deploy/g1d_mains/config_g1d_mains.yaml`
- `deploy/g1d_mains/slots.py`
- `deploy/g1d_mains/mapping.py`
- `deploy/g1d_mains/messages.py`
- `deploy/g1d_mains/pont.py`
- `deploy/g1d_mains/transport_dds.py`
- `deploy/g1d_mains/sources.py`
- `deploy/g1d_mains/teleop.py`
- sur le PC capteur : `deploy/deploy_mujoco/leap_ros_publisher.py`
- avec `--cameras` seulement : `deploy/g1d_mains/cameras.py`, dans un processus séparé (lecture seule : il ne
  publie rien et ne parle pas DDS)

Hors périmètre (présents dans le dépôt, mais ne tournent pas au robot) :

- `deploy/g1d_mains/sim_mujoco.py`, `deploy/g1d_mains/simulateur_dds.py`, `deploy/g1d_mains/serveur_cameras.py`
  (simulation et images de test), `deploy/g1d_mains/outils/`,
  `deploy/g1d_mains/tests/`
- tout `deploy/deploy_mujoco/` sauf `leap_ros_publisher.py` (simulation de la base et de la colonne)
- `deploy/deploy_real/` : code du G1 à jambes, **à ne pas lancer sur le G1-D**
- `legged_gym/`, `deploy/pre_train/`

## Sécurité : répondez à chaque ligne

Chemins relatifs à `deploy/g1d_mains/`.

| Question | Réponse et endroit dans le code |
|---|---|
| D'où part la toute première consigne envoyée ? | De la pose **mesurée** : `armer()` attend `rt/lowstate` (3 s, sinon arrêt sans rien publier, `pont.py:112-118`), refuse une mesure non finie ou hors bornes de plus de 0,3 rad (`pont.py:123-133`), recopie `mode_machine` (`pont.py:136`) et les **35** positions mesurées (`pont.py:138-139`) ; gains par classe (`pont.py:141-142`, valeurs `slots.py:65-85`) ; emplacements absents du G1-D ou non pilotés (0-11, 13, 14, 29, 30, 32, 34) : mode 0, kp = kd = 0 (`pont.py:143`). CRC à chaque message (`pont.py:256`, `transport_dds.py:82`). Le fil de publication tient d'abord cette pose (`__main__.py:304`). |
| Comment les vitesses sont-elles bornées, et à combien ? | Le fil de publication avance chaque consigne vers sa cible d'au plus `vitesse × dt` (`pont.py:281`, `mapping.py:179`), avec `dt` = temps réellement écoulé plafonné à une période (`pont.py:266-270`) : un rattrapage en rafale n'accélère pas. Poignets 1 rad/s, pinces 2 rad/s, épaules et coudes 0,3 rad/s (tableau plus haut). En plus, la consigne reste à ±0,5 rad (poignets) et ±0,18 rad (pinces) de la position mesurée (`pont.py:294`, valeurs `slots.py:81,85`). Côté téléop : rotation relative de la main bornée à ±0,85 / ±0,75 / ±0,75 rad (`mapping.py:137`, `config_g1d_mains.yaml:30`). |
| Comment les butées articulaires sont-elles respectées ? | Toute cible est bornée avant d'être retenue (`pont.py:183`, `slots.py:96`) : poignets ±1,9 / ±1,5 / ±1,5 rad (URDF : ±1,97 / ±1,61), pinces 0 à 5,2 rad (`slots.py:28,85`), épaules et coudes : URDF moins 0,1 rad (`slots.py:68-78`). La téléop ne peut viser que 19-21, 26-28, 31, 33 (`pont.py:164`). |
| Que fait le robot si on appuie sur Ctrl-C ? | Retour lent à la pose de départ mesurée : poignets et pinces d'abord, puis épaules et coudes, aux vitesses ci-dessus (`__main__.py:368`, `375`, `80-81`) ; **puis** arrêt de la publication (`__main__.py:376`). Un second Ctrl-C pendant le retour l'interrompt et arrête la publication (`__main__.py:82`). Testé (robot factice) : sortie plus bas. |
| Que fait le robot si votre capteur (Leap, caméra, manette…) se tait ? | Au-delà de 0,3 s sans trame (`sources.py:140`, `config_g1d_mains.yaml:50`) : message « main PERDUE », aucune nouvelle cible, poignet et pince tiennent leur dernière consigne (`teleop.py:141-144`). Au retour : « main VUE », neutre recapté et référence = consigne publiée, donc aucun saut (`teleop.py:154-158`). Le publieur n'envoie que des trames nouvelles (`../deploy_mujoco/leap_ros_publisher.py:112`) ; l'abonné rejette une trame déjà reçue (`sources.py:94`). |
| Que fait le robot si `rt/lowstate` se tait ? | Au départ : arrêt, rien publié (`pont.py:112-118`). En cours : au-delà de 0,5 s (`config_g1d_mains.yaml:12`), le pont continue de publier en tenant la dernière consigne publiée, et l'écrit ; « revenu » quand ça repart (`pont.py:274-280`). |
| Le fil qui publie vers le robot est-il séparé du calcul ? À quelle cadence publie-t-il ? | Oui : thread `pont-lowcmd` (`pont.py:214`), qui ne fait que publier (`pont.py:227-251`) ; la téléop (100 Hz, `__main__.py:362`) ne fait que poser des cibles. **250 Hz** (`config_g1d_mains.yaml:11`, `pont.py:61`). Écart > 50 ms entre deux messages signalé (`pont.py:243`), plus grand écart affiché toutes les 2 s et à la fin (`pont.py:244`, `__main__.py:376-379`). Une exception dans ce fil est écrite et le fil continue (`pont.py:233-238`). |
| Le dry-run est-il le comportement par défaut ? | Oui : sans `--envoyer`, `envoyer = False` (`__main__.py:292`) et le message est calculé et signé mais jamais écrit (`pont.py:257`). Avec `--envoyer` : deux confirmations au clavier, avant la première publication (`__main__.py:303`) et avant la montée des avant-bras (`__main__.py:312`). Testé par `tests/test_pont.py::test_dry_run_ne_publie_rien` sur le vrai fil. |
| Que fait le script à la fin, avant de cesser de publier ? | Quelle que soit la fin (`q`, fin de durée, Ctrl-C, exception) : `_retour` (`__main__.py:71-83`) ramène poignets et pinces puis bras à la pose de départ mesurée, attend que les consignes y soient, **puis** `pont.arreter()` (`__main__.py:375-376`). Si le fil de publication est déjà mort, il l'écrit (« tenir l'arrêt d'urgence »). |

### Points à confirmer avec vous

1. **Tangage de taille (13, 14) en mode 0.** Votre squelette donnait 300 / 3 à tout emplacement non listé. D'après
   les outils de simulation d'Unitree (`unitree_sim_isaaclab`), le tangage du G1-D est tenu par le robot et piloté
   par `rt/waistpitchcmd` ; nous ne voulons pas le reprendre. Le pont affiche à l'armement les valeurs mesurées de
   12, 13, 14 (`pont.py:154-157`). Merci de nous dire si c'est le bon choix sur votre robot.
2. **Avant-bras levés** : un arrêt brutal du processus (kill, câble arraché) les laisserait retomber après ~300 ms.
   Espace dégagé devant le robot (~0,6 m) ; `--sans-posture` disponible.
3. Seuils de température des pinces (alerte 60 °C, plus d'effort de serrage à 70 °C) : à valider.

## Ce qui a été testé

### Sur le PC Ubuntu du passage : À REMPLIR

Coller ici, depuis `deploy/g1d_mains/PREUVES-<date>.txt`, chaque commande avec sa sortie : tests avec MuJoCo,
mutations, autotest MuJoCo (`[VERIF] OK`), Ctrl-C, et la chaîne DDS (dry-run, envoi, simulateur coupé,
simulateur absent). Le fichier `PREUVES-<date>.txt` est aussi committé avec ce tag.

### Sur la machine de développement (Linux x86_64, Python 3.13, sans MuJoCo, sans SDK Unitree, sans ROS)

Le SDK Unitree, ROS 2 et le SDK Leap y sont remplacés par des modules factices ; MuJoCo par un robot cinématique
factice (`tests/test_lanceur.py`). Sorties complètes : `VALIDATION_G1D.txt`.

```
$ cd deploy && python -m pytest g1d_mains/tests
56 passed, 1 skipped          # 60 tests ; le fichier ignoré, tests/test_sim_mujoco.py (4 tests), demande MuJoCo

$ python -B -m g1d_mains.outils.verifier_mutations    # 13 lignes de sécurité cassées une à une
13/13 mutations détectées

$ python -m g1d_mains.outils.inclinaison_avant_bras
left  posture du YAML {'shoulder_pitch': 0.0, 'shoulder_roll': 0.15, 'shoulder_yaw': 0.0, 'elbow': 0.0} -> -0.00°
coude = +1.57 rad -> -89.96°

# tests/test_lanceur.py : --mode sim --source synthetique --headless --duree 16 --verifier, robot factice
[PONT] armé sur la pose mesurée ; mode_machine=0 ; emplacements en mode 0 : 0, 1, ..., 11, 13, 14, 29, 30, 32, 34
[G1D] mise en posture : atteint
[TELEOP] main left PERDUE : poignet et pince tenus
[TELEOP] main left VUE : neutre capté, référence poignet [-0.104, 0.437, -0.392]
[VERIF] left_wrist_roll_joint    v_max=0.68 rad/s  suivi_max=0.036 rad  amplitude=1.07 rad  corrélation=+0.98
[VERIF] left_dex1                v_max=2.05 rad/s  suivi_max=0.119 rad  amplitude=5.20 rad  corrélation=+0.92
[VERIF] dérive pendant la perte de la main gauche : 0.0000 rad
[VERIF] OK
[G1D] retour des bras à la pose de départ : atteint
[G1D] publication arrêtée ; plus grand écart entre deux publications : 12 ms ; erreurs pont : 0

# tests/test_lanceur.py::test_ctrl_c_retour_puis_arret : Ctrl-C (SIGINT) après 8 s, robot factice
[G1D] Ctrl-C
[G1D] retour poignets et pinces à la pose de départ : atteint
[G1D] retour des bras à la pose de départ : atteint
[G1D] publication arrêtée ; plus grand écart entre deux publications : 18 ms ; erreurs pont : 0
```

## Ce qui n'a PAS été testé

- À METTRE À JOUR après `preuves.sh` : à ce jour, **MuJoCo n'a jamais tourné** (`sim_mujoco.py`,
  `simulateur_dds.py`), ni le SDK Unitree réel (CycloneDDS, CRC), testé seulement avec un SDK factice.
- ROS 2 et le SDK Leap réels : publieur et abonné testés avec des modules factices ; le sens des axes main →
  poignet avec un vrai Leap n'est pas vérifié (premier essai : un seul axe, petite amplitude).
- Le robot G1-D : aucun essai, ni dry-run.
- `unitree_mujoco` (simulateur officiel) : non essayé ; il n'a que le G1 à jambes, sans pinces.
- Les seuils de température des pinces et l'anti-serrage sur un vrai moteur.
