# Unitree G1-D + Dex1-1 : simulation et test des poignets et pinces

Deux parties, séparées :

| Dossier | Rôle | Robot réel ? |
|---|---|---|
| `deploy/g1d_mains/` | **Test poignets + pinces Dex1 au Leap Motion.** Un seul code de commande (le pont `rt/lowcmd`), trois modes : MuJoCo en mémoire, simulateur DDS, G1-D réel. | Oui, en dry-run par défaut. Voir `deploy/g1d_mains/README.md`. |
| `deploy/deploy_mujoco/run_g1d.py` | Simulation MuJoCo de la base et de la colonne (manette, essais `--lift-test`, `--drive-test`, `--collision-test`). | Non : simulation seulement. |

⚠ **Ne lancez pas `deploy/deploy_real/deploy_real.py` sur le G1-D.** C'est le code d'origine du G1 à jambes :
il commande les moteurs de jambes (0-11), absents du G1-D, ramène taille et bras à 0 rad avec des gains
jusqu'à 300, et attend la télécommande du G1 à jambes.

## Simulation de la base et de la colonne

```bash
cd deploy/deploy_mujoco
python run_sim.py --scene flat                         # base + colonne, manette Xbox
python run_sim.py --scene flat --headless --seconds 5  # sans fenêtre
python run_sim.py --lift-test                          # montée / descente de la colonne, bilan chiffré
python run_sim.py --drive-test                         # translation / rotation, charges des roues
python run_sim.py --collision-test                     # contact contre un mur
```

Réglages en ligne de commande (plus de variable d'environnement) : `--scene-xml`, `--hauteur-initiale`,
`--spawn-xy`, et le YAML passé en argument. `--only hands` et `--only all` renvoient vers `deploy/g1d_mains`.

| Entrée | Action |
|---|---|
| Stick gauche vertical | Avancer/reculer |
| Stick droit horizontal | Rotation de la base |
| A | Arrêt moteur (vitesse cible nulle) |
| Start | Quitter |
| LB/RB ou D-pad haut/bas, flèches du clavier | Colonne ±20 mm |
| G / H | Pinces simulées fermées / ouvertes |

## Leap Motion sur un second ordinateur

Le PC A porte le capteur et lance `deploy/deploy_mujoco/leap_ros_publisher.py`. Le PC B lance
`python -m g1d_mains` (simulation ou robot). Les deux : ROS 2, même LAN, **`ROS_DOMAIN_ID=42`** (le robot
utilise le domaine DDS 0 ; on ne s'y mêle pas).

```bash
export ROS_DOMAIN_ID=42
unset ROS_LOCALHOST_ONLY
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET   # Jazzy
```

Si la découverte multicast échoue : réseau privé / pare-feu, isolation Wi-Fi, VPN ; ou pairs explicites
`ROS_STATIC_PEERS` (Jazzy). Topics : `/leap_motion/{left,right}/wrist_pose` (PoseStamped) et
`/leap_motion/{left,right}/fingers` (PoseArray, 5 bouts de doigts, pouce en 0).

Le publieur n'envoie que les trames nouvelles, horodatées à la capture ; une main sortie du champ ou un
capteur débranché cesse d'être publié. Ce comportement est vérifié par
`deploy/g1d_mains/tests/test_config_et_publieur.py::test_publieur_ne_repete_pas_une_trame` (SDK Leap et
ROS factices) ; il n'a pas été vérifié avec un vrai capteur.

## Modèle

- `scene/assets/g1d/g1/` : URDF officiel G1-D Dex1-1 et maillages Unitree (licence BSD-3 conservée).
- Pinces Dex1 de l'URDF : deux mâchoires prismatiques de 0 à 0,041 m. Le vrai robot a **un moteur par pince**,
  emplacement 31 (gauche) / 33 (droite) de `rt/lowcmd`, **0 rad = fermée**, 5,2 rad au plus = ouverte.
  `deploy/g1d_mains` convertit (5,4 rad moteur = 0,041 m, convention des outils de simulation d'Unitree).
- Roues motrices : axe gauche -Y, droite +Y ; colonne `LZ_mt_Joint` + `LZ_it_Joint`, 0 à 0,21 m chacun.
  `Yaw_Joint` tourne autour de Y (tangage de taille) malgré son nom ; `torso_Joint` autour de Z (lacet, emplacement 12).
- Coude à 0 rad : l'axe de roulis du poignet est horizontal (calcul sur l'URDF officiel, voir
  `deploy/g1d_mains/README.md`). C'est la posture « avant-bras horizontaux » du test.

## Ce qui a été exécuté, et ce qui ne l'a pas été

Voir `VALIDATION_G1D.txt` : chaque ligne y donne la commande. Rien n'y est affirmé sans avoir tourné.
