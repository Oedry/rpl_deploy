# Contexte pour une IA qui reprend ou relit ce code

Dépôt `Oedry/rpl_deploy`, branche de travail issue de `Dex1` (commit relu : `818edb0`). Ce document dit
**ce que le code doit faire, sur quel robot, avec quelles règles, et ce qui est prouvé ou non**. Lis-le en
entier avant d'analyser ou de modifier le code. Langue du projet : français (code, messages, docs).

---

## 1. Objectif

Essayer, sur un **Unitree G1-D** (version à roues, sans jambes) équipé de deux **pinces Dex1-1**, le
mouvement des **poignets** (roll, pitch, yaw, 3 moteurs par côté) et des **pinces** (1 moteur par côté)
piloté par les mains d'un opérateur captées par un **Leap Motion**.

- Les **bras ne sont pas téléopérés**. Épaules et coudes tiennent une posture fixe : **avant-bras à
  l'horizontale**, poignets au **milieu de leur course** (amplitude maximale dans les deux sens).
- Deux modes demandés : **test en simulation MuJoCo** et **mode réel sur le G1-D**. Le même code de
  commande sert les deux ; seul le transport change.
- Le code a été réécrit pour répondre à une relecture humaine (note 6/20, « NO-GO robot ») ; la section 7
  relie chaque critique à sa correction et au test qui la prouve.

## 2. Faits matériels (avec leurs sources)

| Fait | Valeur | Source |
|---|---|---|
| Commande bas niveau | topic DDS `rt/lowcmd`, type `unitree_hg::msg::dds_::LowCmd_` (35 `MotorCmd_` : mode, q, dq, tau, kp, kd ; + `mode_pr`, `mode_machine`, `crc`) | SDK `unitree_sdk2_python`, doc Unitree « basic services interface » |
| État | `rt/lowstate`, `LowState_` (35 `MotorState_` : q, dq, tau_est, temperature[2], motorstate…) | idem |
| `mode_pr` | 0 (PR) ; `mode_machine` : recopié de `rt/lowstate` (sinon la commande est ignorée) | exemple officiel `g1_low_level_example.py` |
| CRC | `CRC().Crc(msg)` du SDK Python (bibliothèque .so : Linux x86_64 / aarch64 seulement) | SDK |
| Poignets | emplacements 19, 20, 21 (gauche) et 26, 27, 28 (droite) = roll, pitch, yaw | SDK (`G1JointIndex`), xr_teleoperate |
| Bras | 15-18 (gauche), 22-25 (droite) : épaule pitch, roll, yaw, coude | idem |
| Pinces Dex1 « internes » | emplacement **31 gauche, 33 droite** ; **0 rad = fermée**, ouverte vers 5,4 (Unitree), **5,2 au plus** ici (butée mesurée ≈ 5,35 par le relecteur) | xr_teleoperate `G1_29_Arm_Internal_Dex1_Controller` (`--ee dex1_internal`), unitree_sim_isaaclab `g1d_state.py`, relecture |
| Gains Unitree | pince kp 5 / kd 0,05 ; poignets 40 / 1,5 ; bras 80 / 3 | xr_teleoperate |
| G1-D : emplacements | 12 = lacet de taille (`torso_Joint`) ; 13 = tangage de taille (`Yaw_Joint`, malgré son nom) piloté par le robot via `rt/waistpitchcmd` ; 0-11 et 14 absents | unitree_sim_isaaclab (`action_provider_g1d_dds.py`, `g1d_state.py`) |
| Emplacements ≥ 29 non utilisés | `mode = 0`, `kp = kd = 0` | xr_teleoperate (internal Dex1) |
| Cadence | 250 Hz (xr_teleoperate) ; le bras « décroche » après ~300 ms sans message (mesuré par le relecteur) | xr_teleoperate, relecture |
| Butées (URDF officiel `g1_d_with_dex1_1.urdf`) | coude −1,047 à 2,094 ; poignet roll ±1,972, pitch/yaw ±1,614 ; mâchoire Dex1 0 à 0,041 m | URDF dans `deploy/deploy_mujoco/scene/assets/g1d/` |
| Avant-bras horizontal | **coude = 0 rad** (axe de roulis du poignet à 0,00° de l'horizontale ; 1,57 rad = pendant) | calcul sur l'URDF : `python -m g1d_mains.outils.inclinaison_avant_bras` |
| Frottement / inertie des bras du G1-D réel | armature et frottement sec par articulation | unitree_sim_isaaclab `robots/sysid/g1d.py` (identifié par Unitree le 2026-11-23) |

**À NE PAS lancer sur le G1-D** : `deploy/deploy_real/deploy_real.py` (code du G1 à jambes : commande les
moteurs 0-11, ramène taille et bras à 0 rad avec des gains jusqu'à 300).

**Règles de passage imposées par l'équipe du robot** : notre PC est le seul à publier ; pas de `ssh`/`sudo`
sur le robot, rien à installer dessus, pas de changement d'IP ; dry-run d'abord ; premier mouvement : un
seul poignet, petite amplitude ; un mentor tient l'arrêt d'urgence. ROS 2 du Leap sur `ROS_DOMAIN_ID=42`
(le robot est sur le domaine DDS 0).

## 3. Architecture

```
PC capteur                         PC opérateur (ce paquet)                                    Robot / simulateur
leap_ros_publisher.py ─ROS 2──▶ sources.LeapROS ─▶ teleop.TeleopMains ─viser()─▶ pont.PontMains ─▶ transport ─▶ rt/lowcmd
 (domaine 42, trames neuves)     (repère main, écart)  (neutre, filtre, pince)    (seul écrivain,    │            ◀ rt/lowstate
                                                                                   250 Hz)           ├ TransportDDS (SDK Unitree) : réel (dom. 0) ou simulateur_dds (dom. 1, lo)
                                                                                                     └ TransportMuJoCo : sim_mujoco.EmulateurG1D dans le processus
```

| Fichier (`deploy/g1d_mains/`) | Rôle | Dépendances |
|---|---|---|
| `slots.py` | Table des 35 emplacements : rôle (TELEOP, POSTURE, TENU, LIBRE), gains, bornes, vitesse max, écart max à la mesure | aucune |
| `mapping.py` | Fonctions pures : écart pouce-doigts, fermeture, `q_pince = 5,2 (1 − fermeture)`, repère main, rotation relative (décomposition X-Y-Z = chaîne roll-pitch-yaw), filtre 2ᵉ ordre, limiteur, anti-serrage | numpy |
| `config.py` + `config_g1d_mains.yaml` | **Seul endroit des réglages** ; validation (pince ≤ 5,2, signes ±1, vitesse posture ≤ 0,5…) | PyYAML |
| `messages.py` | `CommandeBasse` / `EtatBas` : mêmes champs que LowCmd_ / LowState_, sans SDK | aucune |
| `pont.py` | `PontMains` : armement sur la mesure, fil de publication à cadence fixe, dry-run, propriétaires, limites | — |
| `transport_dds.py` | SDK officiel : `ChannelFactoryInitialize`, `ChannelPublisher/Subscriber`, CRC ; `verifier_services()` (lecture seule) | unitree_sdk2py |
| `sim_mujoco.py` | `EmulateurG1D` : applique au modèle MuJoCo la loi des moteurs Unitree (`kp(q−q̂) + kd(dq−dq̂) + tau`, sans gravité compensée) ; pince = moteur → 2 mâchoires ; coupe les moteurs sans commande 0,3 s ; tient colonne et tangage comme le robot | mujoco |
| `simulateur_dds.py` | L'émulateur derrière de vrais topics DDS (méthode sim2real d'Unitree) | mujoco, unitree_sdk2py |
| `sources.py` | `LeapROS` (abonné ROS 2, rejet des trames répétées) ; `SourceSynthetique` (sim seulement) | rclpy (Leap) |
| `teleop.py` | `TeleopMains` : main → cibles des 8 emplacements TELEOP ; neutre, perte/retour, recentrage, calibration pince ; `Restriction` (côtés, organes, échelle d'amplitude) pour le premier essai | — |
| `__main__.py` | Lanceur : modes, confirmations, posture, boucle 100 Hz, retour, autotest `--verifier` | — |
| `cameras.py` | Fenêtre des caméras (tête + 2 poignets), **processus séparé, lecture seule** ; protocole teleimager d'Unitree (REQ `GET_DATA` port 60000, puis SUB ZMQ d'images JPEG) ; ouverte par `--cameras` | pyzmq, OpenCV |
| `serveur_cameras.py` | Service d'images de test au même protocole (mire, ou vues MuJoCo via `sim_mujoco.TacheCameras`), lié à 127.0.0.1 | pyzmq, OpenCV |
| `outils/` | `verifier_mutations.py` (13 lignes de sécurité cassées une à une) ; `inclinaison_avant_bras.py` ; `preuves.sh` (tous les essais sans robot, sorties dans un fichier) | — |
| `tests/` | 60 tests pytest (les 4 de `test_sim_mujoco.py` sont ignorés sans MuJoCo) | pytest |

Fichiers modifiés hors du paquet : `deploy/deploy_mujoco/leap_ros_publisher.py` (trames neuves seulement,
horodatées à la capture, plus de topic `pinch_gap`, erreurs écrites) ; `run_g1d.py`, `controllers/g1d.py`,
`controllers/g1d_math.py` (code Leap/IK mort retiré, réglages en arguments, formatés) ; `run_sim_original.py`
(mode mains → message d'erreur) ; docs. Supprimés : `controllers/hands_leap.py`, `controllers/g1d_leap.py`,
`run_g1d_lift_stable.py`, `LISEZMOI_V4…V8.txt`.

## 4. Invariants de sécurité (à ne jamais casser)

1. **Un seul écrivain** de `rt/lowcmd` : le fil du pont. La téléop n'appelle que `viser(i, q)`, permis
   seulement pour 19-21, 26-28, 31, 33 (`ValueError` sinon). Bras : `viser_pose` (posture, retour).
   Emplacement 12 : tenu sur sa mesure, non pilotable.
2. **Départ depuis la mesure** : le premier message recopie les 35 `q` mesurés et `mode_machine`. Mesure hors
   bornes (> 0,3 rad) ou non finie : refus, rien publié. `rt/lowstate` muet 3 s : arrêt, rien publié.
3. **Dry-run par défaut** en `sim-dds` et `reel` : sans `--envoyer`, le pont calcule et signe mais ne publie
   pas. Avec `--envoyer` : deux confirmations clavier (publication, puis posture).
4. **Poignet relatif** : consigne = référence + rotation relative de la main depuis son neutre. Référence =
   consigne publiée au moment de la capture (jamais 0 rad absolu), ou milieu de course sur « n ».
5. **Vitesses** : poignets 1 rad/s, pinces 2 rad/s (moteur), bras 0,3 rad/s ; calculées sur le temps
   réellement écoulé, plafonné à une période (pas d'accélération en rafale).
6. **Près de la mesure** : consigne publiée à ±0,5 rad (poignets) et ±0,18 rad (pinces, comme
   xr_teleoperate : effort de serrage ≤ 0,9 N·m) de la position mesurée.
7. **Pannes** : main perdue → cibles tenues ; retour → neutre recapté sans saut ; `rt/lowstate` muet → dernière
   consigne tenue ; exception dans le fil → écrite, fil vivant ; Ctrl-C / exception / fin → retour lent
   (poignets+pinces, puis bras) à la pose de départ mesurée, **puis** arrêt de la publication.
8. **Pince** : convention unique 0 = fermée ; aucune touche ni variable d'inversion ; serrage > 20 s →
   effort réduit ; ≥ 70 °C → plus d'effort de serrage (ouvrir reste possible).
9. **Caméras hors du chemin de commande** : la fenêtre est un autre processus qui ne fait que recevoir des
   images ; le pont ne l'attend jamais.
10. **Jamais** de `ReleaseMode`. Aucune requête aux services du robot par défaut ; `--interroger-services` :
   lecture seule du sélecteur de modes, refus si un service est actif.

## 5. Ce qui est prouvé, ce qui ne l'est pas

Tout est consigné dans `VALIDATION_G1D.txt` (racine), avec les commandes. Résumé :

- **Exécuté** (Linux, Python 3.13) : 46 tests réussis ; bout en bout du lanceur avec un robot cinématique
  factice (posture, téléop synthétique, perte et retour de main, autotest OK, retour, arrêt ; Ctrl-C) ; 13/13
  mutations de lignes de sécurité détectées par les tests ; ruff (PEP 8, docstrings Google, 110 car.) :
  0 remarque sur le paquet et le publieur.
- **Jamais exécuté** : MuJoCo (non installable dans l'environnement de travail) → `sim_mujoco.py` et
  `simulateur_dds.py` n'ont jamais tourné ; SDK Unitree réel, ROS 2, SDK Leap (testés avec des modules
  factices) ; robot.
- Première chose à faire sur une machine avec MuJoCo :
  `cd deploy && python -m pytest g1d_mains/tests -v` puis
  `python -m g1d_mains --mode sim --source synthetique --headless --duree 30 --verifier`.

La demande de relecture remplie (avec les références `fichier:ligne`) est `DEMANDE-DE-REVIEW.md` à la racine.
Premier essai au robot : `--cotes left --organes roll --echelle-amplitude 0.3` (un poignet, un axe, 30 %).

## 6. Points à confirmer avec l'équipe du robot (hypothèses du code)

1. **Emplacement 12 (lacet de taille)** : tenu à kp 180 / kd 2,6 (valeurs du relecteur). Unitree (sim)
   indique que le G1-D réel le pilote par `rt/lowcmd` ; xr_teleoperate utiliserait 300 / 3.
2. **Emplacements 13 et 14 (tangage de taille)** : laissés en **mode 0**. Divergence volontaire avec le
   squelette du relecteur (qui donnait 300 / 3 à tout emplacement non listé) : selon Unitree, le tangage
   du G1-D est tenu par le robot et piloté par `rt/waistpitchcmd` ; un `rt/lowcmd` en mode 1 à kp 300 le
   prendrait en charge avec une raideur bien plus faible (charge de gravité mesurée jusqu'à ~55 N·m →
   affaissement possible). Le pont affiche les valeurs mesurées de 12, 13, 14 à l'armement : tronc droit
   attendu. **À vérifier en dry-run avant `--envoyer`.**
3. Emplacements 0-11, 29, 30, 32, 34 : mode 0 (absents sur le G1-D, comme xr_teleoperate pour ≥ 29).
4. Seuils de température des pinces (60 / 70 °C) : non documentés publiquement, à valider.
5. Posture : soulever les avant-bras demande un espace libre devant le robot (~0,6 m) ; un arrêt brutal du
   processus (kill, coupure réseau) relâche les moteurs après ~300 ms : les avant-bras retombent.
6. Point 🟡5 de la relecture (« mâchoires à 1,8 m/s ») : dans le manifeste, la vitesse URDF des mâchoires
   vaut 0,2 m/s, et `min(0,2, 1,8)` donnait déjà 0,2 m/s. La rampe est maintenant explicite (0,2 m/s) dans
   `controllers/g1d.py`, qui ne sert plus au test des mains.

## 7. Critiques de la relecture → corrections → preuves

| Critique | Correction | Preuve |
|---|---|---|
| 🔴1 Publier sur ROS ne commande pas le robot | Pont `rt/lowcmd` (SDK Unitree) : `pont.py` + `transport_dds.py` | `test_transport_dds.py` (SDK factice) ; pas d'essai réel |
| 🔴2 Deux contrôleurs Leap, conventions de pince opposées | `hands_leap.py` et `g1d_leap.py` supprimés ; un seul : `sources.py` + `teleop.py` ; 0 = fermée | `test_pince_0_est_fermee_et_5_2_ouverte`, mutation « convention inversée » |
| 🔴3 La doc affirme ce que le code ne fait pas | Publieur corrigé (trames neuves) ; docs réécrites ; `VALIDATION_G1D.txt` = sorties réelles | `test_publieur_ne_repete_pas_une_trame` |
| 🔴4 Poignets en angle absolu | Référence + rotation relative | `test_main_au_neutre_ne_ramene_pas_le_poignet_a_zero` |
| 🔴5 Deux écrivains sur les mêmes moteurs | Un seul fil écrit ; propriétaires par emplacement | `test_un_seul_proprietaire` |
| 🔴6 Ni dry-run, ni arrêt, ni départ mesuré | `--envoyer`, confirmations, armement sur la mesure, retour puis arrêt, 250 Hz, pire écart affiché | `test_dry_run_ne_publie_rien` (vrai fil), `test_premier_message_recopie_la_mesure`, `test_bout_en_bout_synthetique` |
| 🔴7 Un seul programme sur le robot | Aucun `ReleaseMode`, aucune requête aux services par défaut, rien installé sur le robot | lecture de `transport_dds.verifier_services` |
| 🟠1 `except Exception: pass` | Toute exception est écrite (première fois puis périodiquement) | `test_la_boucle_survit_a_une_erreur`, `test_message_illisible_compte_et_ecrit` |
| 🟠2 Poignets trop rapides | 1 rad/s par le pont | `test_vitesse_poignet_bornee_a_1_rad_s`, `test_rafale_n_accelere_pas` |
| 🟠3 Perte / retour de la main | Messages PERDUE / VUE ; neutre recapté au retour | `test_main_perdue_tenue_puis_reprise_sans_saut` |
| 🟠4 Pince réelle | 5,2 (1 − f), emplacements 31/33, kp 5 / kd 0,05, anti-serrage, touche `I` supprimée | `test_gains_et_modes_par_classe`, `test_anti_serrage_*` |
| 🟡1 Versions en zip | Fichiers `LISEZMOI_Vx` supprimés ; travail sur une branche git | — |
| 🟡2 `sys.path` vers Humble | Retiré (publieur et abonné) | — |
| 🟡3 Code mort | `leap`, `lost`, `ik`, `calibrate`, `palm_local`, `run_g1d_lift_stable.py` supprimés | — |
| 🟡4 `pinch_gap` publié, jamais lu | Topic retiré ; écart calculé une fois (`mapping.ecart_pouce_doigts`) | `test_publieur_ne_repete_pas_une_trame` |
| 🟡6 Réglages éparpillés | YAML unique ; variables d'environnement de `run_g1d.py` → arguments | — |
| 🟡7 Pas de tests des mains | 49 tests ; vérification par mutations | `outils/verifier_mutations.py` |
| ⚪ Style | Paquet et publieur : 0 remarque ruff ; anciens fichiers G1-D : 1 865 → 62 | `VALIDATION_G1D.txt` §5 |

## 8. Conventions

- Unités SI. Angles en rad. Pince en **rad moteur** côté robot ; en m (mâchoire) seulement dans MuJoCo
  (5,4 rad = 0,041 m).
- Côtés : `"left"`, `"right"`. Repère robot : x devant, y à gauche, z en haut. Leap « desktop » : x droite,
  y haut, z vers l'opérateur.
- Rotation relative de la main : `R_rel = R_neutreᵀ · R_main`, décomposée en `Rx(roll)·Ry(pitch)·Rz(yaw)`,
  multipliée par `gain × signe`, bornée par `amplitude_rad`.
- Les tests MuJoCo utilisent `pytest.importorskip("mujoco")`.

## 9. Pistes de relecture utiles pour une IA

- Vérifier la cohérence entre `slots.py` et la doc Unitree la plus récente du G1-D (indices 12-14, 31/33).
- Faire tourner `test_sim_mujoco.py` et l'autotest MuJoCo ; si l'émulateur diverge, regarder
  `EmulateurG1D._appliquer` (amortissement implicite via `actuator_biasprm[:, 2]`, intégrateur
  `implicitfast` requis ; raideur explicite ; pince : force par mâchoire `0,5·k·τ_moteur`, k = 131,7 rad/m).
- Vérifier le sens des axes poignet main → robot sur le vrai Leap (signes dans le YAML, jamais en cours
  d'essai) : premier essai réel avec un seul poignet, petite amplitude.
- Ne pas ajouter de publication directe hors du pont, ni de `ReleaseMode`, ni de variable d'environnement.
