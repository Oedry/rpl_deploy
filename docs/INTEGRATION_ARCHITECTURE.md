# INTEGRATION_ARCHITECTURE — Intégration de G1 Scanner dans rpl_deploy

> **RÉVISION 3** (mission corrective 2, verrouillage technique avant M2) —
> remplace la révision 2. Corrections principales :
> 1. **Planification locomotrice** : rotation sur place non présumée ;
>    distinction limites configurées / capacités mesurées ; `max_cmd`
>    requalifié (échelle du contrôleur manuel, pas une limite physique
>    de la policy) ; essais de caractérisation obligatoires (§2) ;
>    posture STAND certifiée par indicateurs, pas par cmd_vel=0 (§2.3).
> 2. **Capteurs** : recherche approfondie sur l'URDF officiel
>    `unitree_ros/robots/g1_description` — `d435_link` et `mid360_link`
>    extraits de TOUTES les variantes ; **le montage inversé du MID-360
>    n'est pas universel** (§3.2) ; D435i : FOV depth 87°×58°, FOV RGB
>    69°×42°, intrinsics/repères distincts, extrinsèque RGB-depth
>    (§3.3) ; extrinsèques de l'exemplaire hackathon non inventées (§3.5).
> 3. **Dépendances** : conflit Open3D 0.17.0 / NumPy 2.x corrigé —
>    M2 par défaut en NumPy < 2 ; toute montée d'Open3D est une décision
>    séparée validée par les tests géométrie/couleur/reconstruction (§4).
> 4. **Enveloppe de sécurité** : plus aucun « 0,77 m » fixe — formule
>    `r_obs + r_robot(mesuré) + 0,42` et volume balayé incluant
>    rotations et déplacements (§5).
> 5. **Git** : `dev/3d_reconstruction` créée immédiatement depuis main
>    @f7d1217 ; toutes les missions d'intégration s'y déroulent ;
>    manipulation reste sur `dev/manipulation` (§7).
>
> Analyse uniquement : aucun code fonctionnel, aucun push, aucune fusion.
>
> Niveaux de preuve : **[confirmé]** lu dans le code (fichier:ligne) ;
> **[urdf]** lu dans le dépôt officiel unitree_ros (fichier) ;
> **[doc-publique]** documentation officielle constructeur/driver ;
> **[supposé]** déduction à valider ; **[inconnu]** à déterminer ;
> **[mesuré]** obtenue par essai de caractérisation (à produire) ;
> **[physique à confirmer]** nécessite l'exemplaire hackathon.

---

## 0. Résumé exécutif

| | rpl_deploy | G1 Scanner |
|---|---|---|
| Rôle | Robot : modèle, physique, locomotion RPL | Scanner : perception, carto, planification de scan, reconstruction |
| Modèle G1 | 29/43 dof Holosoma, base libre `pelvis` [confirmé] | 23 dof Unitree (`unitree_mujoco/g1_23dof.xml`) [confirmé] |
| Pilote | policy ONNX → positions → PD couple → `d.ctrl` [confirmé] | `SimulatedWalker` cinématique → écriture qpos [confirmé] |
| ROS | aucun package ; rclpy mains Leap (→ dev/manipulation) [confirmé] | ROS 2 Humble complet [confirmé] |
| Capteurs sim | `head_camera` fovy 58, IMU site, forces de pied ; pas de D435/MID-360 [confirmé] | `d435i_rgb_camera` torso (origine = `d435_link` URDF rev_1_0, orientation à revalider) [confirmé+urdf] |
| Capteurs physiques | D435i + MID-360 tête, extrinsèques variant URDF **et exemplaire** [urdf + physique à confirmer] | — |

**Conflit central inchangé** : le scanner écrit `qpos[base]`
(pipeline_backend.py:384,519) vs contrat rpl (docs/03:117-119). Coutures
conservées : éditeur d'état dans le sim + injection /cmd_vel ; le
planificateur devient natif dans l'espace réalisable **mesuré** de la
policy (§2), et la référence capteur devient l'URDF officiel + matériel
documenté (§3).

---

## 1. Architectures initiales (synthèse inchangée) [confirmé]

- `run_sim.py` : physique 500 Hz, policy 50 Hz (configs/rpl_lane_43dof.yaml:18-19) ;
  `JointArbiter` fusionne locomotion/bras/mains (arbiter.py:64-87).
- Locomotion manuelle : manette pygame → `target_cmd` (locomotion.py:112,
  413-418) ; **`max_cmd` (rpl_lane.yaml:39) ne sert qu'à l'échelle des
  axes manette** (locomotion.py:271-273) — voir §2.1.
- Policy RPL : obs [1,5761] (5×115 + depth 48×27), actions [1,29],
  `q_target = STAND + 0.25×action` (rpl_lane.py:228-232) ; **vy forcé 0**
  (rpl_lane.py:202) ; verrou crouch (< 0,70 m ou |waist_yaw| > 0,10 rad
  annule la marche, rpl_lane.py:177-183) ; `stand` one-way.
- Scènes : `rpl_terrain_29/43dof.xml`, `rico_scene_*` ; jamais les
  `g1_*_freebase_local.xml` seuls (LISEZMOI.md:110-116).
- Capteurs MJCF : site `imu` torso (framequat/gyro/accelerometer/
  framepos/framelinvel, xml:577-582), forces de pied (:585-588) ;
  caméras `head_camera` (fovy 58, :242) / `cam_front_depth` / `cam_back_depth`.
- Mains Leap → **branche dev/manipulation** (§7).
- G1 Scanner : backend propriétaire de la sim (topics /clock, /camera/*,
  /tf @10 Hz, pipeline_backend.py:93-114 ; depth raycast :310-347 ;
  écriture qpos :384,519) ; planification zone avec marge 0,42 m +
  rayon 0,35 m (zone_route.py:15,19) ; TSDF Open3D + statuts qualité
  GT-free (recon_quality.py) ; UI HTTP :8090.

---

## 2. Planification locomotrice native (décision 1, corrigée)

### 2.1 Limites configurées ≠ capacités mesurées

**Ce que le code garantit réellement [confirmé]** :
- la commande de la policy est un vecteur 3D `(vx, vy, wz)` transmis tel
  quel à l'obs (`command_lin_vel`, `cmd_ang_vel`, rpl_lane.py:184-227) ;
  **aucun clamp de commande n'existe dans rpl_lane.py** (seuls la
  hauteur et le waist sont clampés, :175,180) ;
- `max_cmd [1.0, 0.0, 1.0]` (rpl_lane.yaml:39) n'est utilisé **que**
  pour mettre à l'échelle les axes de la manette (locomotion.py:271-273)
  : c'est l'échelle du contrôleur **manuel**, pas une limite physique
  garantie de la policy ;
- **vy ≡ 0** est forcé par la lane (rpl_lane.py:202) : c'est une
  décision d'entraînement, fiable, mais les capacités restantes (vx max
  réel, wz max réel, accélérations réellement suivies, débattement en
  virage serré) sont **inconnues tant qu'elles n'ont pas été mesurées**.

**Conséquence de méthode** : aucune primitive de planification n'est
admise au catalogue tant qu'elle n'a pas passé les essais de
caractérisation (§2.2). Les valeurs 1,0 m/s / 1,0 rad/s sont des
**bornes de configuration de l'interface manuelle**, utilisées comme
hypothèse de dimensionnement maximale, jamais comme capacités établies.

**Rotation sur place** : la commande `(vx=0, wz≠0)` est transmissible,
mais **rien ne prouve que la policy l'exécute fidèlement** (entraînée
avec auto-walk one-way, transitions stand/walk, dérive de yaw) : elle
est **exclue du catalogue de primitives** tant que la caractérisation
n'a pas démontré le rayon de giration effectif et la dérive de cap.
Les demi-tours des plans seront construits sur la primitive mesurée
(fréquent : virage en arc plutôt qu'un demi-tour sur place).

### 2.2 Essais de caractérisation (prérequis M5, scènes rpl, sim)

Protocol hors ligne (bag + éditeur d'état), chaque essai répété n≥5
fois, métriques = consigne vs réalisée (odométrie TF), dérive, temps de
stabilisation :

| Essai | Ce qui est mesuré |
|---|---|
| Avant (paliers de vx) | vx max soutenable, erreur de suivi, oscillation, dérive latérale |
| Arrière | réalisabilité et vitesse max arrière (non garanti) |
| Rotation (paliers de wz, vx=0) | **rayon de giration effectif** (le pelvis n'est pas le centre), wz max soutenable, dérive de cap/translation parasite |
| Virages (vx + wz combinés) | rayon de virage minimal réalisable, écart de trajectoire |
| Arrêt (cmd→0 en marche) | distance d'arrêt, temps, overshoot |
| Stabilisation | convergence du base height/attitude vers STAND, résidus (§2.3) |
| Redémarrage après arrêt | latence stand→walk (one-way flag), premier pas (transitoire) |
| Endurance d'un segment long | dérive cumulée, stabilité (chute/oscillation) |

Sortie : un **catalogue de primitives mesurées** [mesuré] avec marges
de suivi (enveloppes d'erreur), qui remplace toute hypothèse de
capacité. Les comparaisons Dubins / state lattice / allées orientées ne
sont faites **que sur ce catalogue** (même scène, même conditions).

### 2.3 Posture STAND certifiée pour les acquisitions

Un `cmd_vel = 0` ne certifie **pas** la stabilisation (la policy peut
être en transitoire, la dérive de yaw continue, le `stand` one-way
retarde). Le passage en posture d'acquisition est un **état explicite
de l'exécuteur**, certifié par des indicateurs mesurables :
- cmd = 0 maintenue pendant T_conf (à calibrer par l'essai
  « stabilisation ») ;
- attitude/hauteur du base dans une tolérance autour de STAND sur
  toute la fenêtre (état joints + TF) ;
- **support statique confirmé** (§2.3.1 : capteurs de force croisés
  avec les contacts MuJoCo) ;
- vitesse angulaire (gyro) sous seuil.
Tant que la certification échoue : pas d'acquisition, statut publié à
l'UI (« en stabilisation » / « stabilisation échouée »). Les
acquisitions pendant la marche restent interdites en V1
[choix conservateur ; réévalué après caractérisation].

#### 2.3.1 Certification des appuis — ce que les capteurs de force mesurent réellement

Les 8 capteurs MuJoCo `<force site="*_foot_contact_N">` (xml:584-593)
ne constituent **pas** huit mesures indépendantes de contact au sol :
- chaque site est porté par un corps **fictif quasi-massique**
  (`dummy_lf_1..4` / `dummy_rf_1..4`, masse 0,0001 kg, soudé au corps
  du pied, xml:125-143) ;
- un capteur `<force>` MuJoCo mesure la force d'interaction entre le
  corps portant le site et **son corps parent** (dummy ↔ pied) — c'est
  la charge transmise à la jonction, qui inclut l'inertie du corps
  enfant (négligeable ici : 0,0001 kg) mais reste une mesure
  **interne**, pas une lecture du contact sol ;
- les contacts physiques sont ailleurs : ils sont décrits par
  `mjData.contact` (géométries en contact, positions, normales) et les
  forces de contrainte correspondantes (`mjData.efc_force`, ou
  mécanisme équivalent selon la version MuJoCo) — la force de contact
  réelle au sol peut être distribuée entre des points qui ne coïncident
  pas avec les sites.

**Protocole de validation de la détection d'appuis (prérequis M5a)** :
croiser systématiquement, pendant les essais de caractérisation :
1. les 8 capteurs `<force>` (somme par pied, composante verticale) ;
2. `mjData.contact` : existence/position de contacts pied-sol (géoms
   attendus), nombre et localisation ;
3. `efc_force` : forces de contrainte normalisées sommées par pied.
Validation requise : cohérence des trois sources (la somme des charges
verticales ≈ poids du robot en support statique, répartition
gauche/droite cohérente avec les contacts réels). Un écart durable
entre capteurs internes et contacts réels disqualifie les capteurs
internes comme critère de certification.

**Cas de test d'appui (obligatoires, n≥5 chacun)** :
| Cas | Ce qui doit être discriminé |
|---|---|
| Double appui | charge répartie, les deux pieds certifiés |
| Appui simple | un pied ≈ charge totale, l'autre ≈ 0, contacts réels cohérents |
| Pied levé | pied levé détecté (capteur ≈ 0 ET aucun contact réel), aucune certification de ce pied |
| Balancement | transitions dynamiques entre appuis suivies sans faux statique |
| Contact latéral (contre un mur/obstacle) | charge latérale détectée ≠ support vertical, pas certifié comme appui |
| Robot appuyé contre un obstacle | contact non-pied identifié par `mjData.contact` (géom ≠ sol), exclus du critère d'appui |

**Règle de certification** : une posture STAND n'est certifiée que si
les critères de **stabilité** (attitude, hauteur, gyro, fenêtre
temporelle) et de **support** (charges verticales cohérentes avec les
contacts réels, répartition attendue) sont **simultanément** satisfaits.

### 2.4 Intégration des erreurs de suivi et des limites dynamiques

Le planificateur intègre :
- **enveloppe de suivi** : autour de chaque primitive, l'erreur mesurée
  (moy + k·σ, k documenté) élargit le volume balayé effectif — jamais
  absorbé dans la marge de sécurité 0,42 (distinction rayon physique /
  marge / erreur de suivi conservée : trois notions séparées) ;
- **dérive** : budget de dérive de cap par segment (mesuré) + seuil de
  replanification ;
- **dynamique** : rampes et transitions stand↔walk modélisées dans le
  coût et la faisabilité des connecteurs (pas de connexion qui exige un
  arrêt-redémarrage non modélisé) ;
- **retour d'état** : suiveur de cap + replanification locale si l'écart
  dépasse le seuil (calibré sur les essais) ; arrêt sûr + signal UI si
  l'écart ou un obstacle observé invalide le segment ;
- **honnêteté** : un segment que le catalogue [mesuré] ne couvre pas est
  déclaré non réalisable (jamais planifié « pour voir »).

### 2.5 Comparaison des méthodes (M5, sur le catalogue mesuré)
Dubins/arcs vs state lattice vs allées orientées étendues : comparées
uniquement sur les primitives [mesurées], mêmes scènes, mêmes
conditions ; critères lexicographiques inchangés (sécurité > couverture
> distance > rotations). Le choix est une **décision M5 documentée**,
pas un choix a priori.

---

## 3. Capteurs physiques et URDF (décision 2, corrigée)

### 3.1 Source de référence
Dépôt officiel : `github.com/unitreerobotics/unitree_ros`,
`robots/g1_description` (URDF + meshes + `motor_info.md`). Les liens
`d435_link` et `mid360_link` existent dans les URDF officiels
[urdf]. Driver ROS 2 réel (docs.quadruped.de) : `realsense_d435i.launch.py`
(par défaut au bringup), `livox_mid360.launch.py`, `g1_description`
pour la TF, ROS_DOMAIN_ID=10, namespace `g1_unit_001` [doc-publique].

### 3.2 Extrinsèques officielles par variante [urdf, mesuré sur les fichiers]

| Variante URDF | d435 (xyz, torso) | d435 rpy | mid360 (xyz, torso) | mid360 rpy |
|---|---|---|---|---|
| `g1_23dof.urdf` | 0.0576235, 0.01753, **0.41987** | 0, **0.8308**, 0 | 0.0002835, 0.00003, 0.40618 | 0, 0.0401, 0 (**non inversé**) |
| `g1_29dof.urdf` | idem 0.41987 | idem | idem 0.40618 | **non inversé** |
| `g1_29dof_lock_waist.urdf` | idem 0.41987 | idem | idem 0.40618 | **non inversé** |
| `g1_dual_arm.urdf` | idem 0.41987 | idem | idem 0.40618 | **non inversé** |
| `g1_23dof_rev_1_0.urdf` | idem, **0.42987** | idem 0.8308 | idem, 0.428434 | **π, 0.0511, 0 (inversé)** |
| `g1_29dof_rev_1_0.urdf` | idem 0.42987 | idem | idem 0.428434 | **inversé** |
| `g1_29dof_lock_waist_rev_1_0.urdf` | idem 0.42987 | idem | idem 0.428434 | **inversé** |
| `g1_29dof_mode_10…18.urdf` (+ `_with_dex1_1`) | idem 0.42987 | idem | idem 0.428434 | **inversé** |
| `g1_comp.urdf` | idem 0.42987 | idem | idem 0.428434 | **inversé** |
| `g1_pl.urdf` | — absent — | — | — absent — | — |

Conclusions :
1. **Deux générations** : pré-rev (mid360 droit, z 0.406) vs rev_1_0 /
   mode_* (mid360 **inversé roll=π**, z 0.428). Le montage inversé
   n'est **pas universel** — la révision 2 est corrigée.
2. La D435 garde la même orientation (pitch 0.8308 rad ≈ 47,6° vers le
   bas) et le même xy partout ; seule la hauteur change (0.41987 →
   0.42987 en rev_1_0).
3. La caméra des scènes f* du scanner est posée exactement à
   l'origine `d435_link` **rev_1_0** (0.0576235, 0.01753, 0.42987
   [confirmé f9 vs urdf]) — l'ORIGINE est alignée, l'orientation
   (quaternion MuJoCo vs rpy URDF, conventions caméra) reste **à
   revalider pixel/pixel en M3**.
4. L'orientation du MID-360 de l'exemplaire hackathon dépend de la
   variante réellement embarquée : **à identifier sur place, jamais
   supposée** (§3.5).

### 3.3 D435i — caractéristiques à modéliser [doc-publique Intel]

- **Depth** : FOV **87° × 58°** (H×V), portée utile ~0,3–3 m ;
- **RGB** : FOV **69° × 42°** (H×V) — **champ plus étroit que la depth**
  (recadrage ~74 %) ;
- **intrinsics et repères optiques DISTINCTS** : `camera_depth_optical_
  frame` vs `camera_color_optical_frame` ; le scanner actuel publie un
  seul repère (pipeline_backend.py:556-571) — à séparer ;
- **extrinsèque RGB↔depth** (baseline ~50 mm, calibration usine) :
  indispensable au calage couleur sur profondeur — le pipeline
  couleur/TSDF actuel suppose un repère partagé [confirmé ; adaptation
  M3 requise] ;
- **résolution/fréquence choisies explicitement** (proposition M3, à
  valider : depth 848×480 @15 Hz pour le scan (RAM/perf), RGB 1280×720
  @15 Hz ; toute autre combinaison doit être justifiée et documentée).
  Le flux 1280×720×30 du driver réel reste la référence fonctionnelle
  [doc-publique driver].

### 3.4 Publication ROS 2 cible (éditeur d'état M3)
- `/camera/depth/image_rect_raw` + `camera_info` (repère depth optique) ;
- `/camera/color/image_raw` + `camera_info` (repère couleur optique,
  intrinsics RGB distincts) ;
- extrinsèque RGB↔depth publiée via l'arbre TF issu de l'URDF ;
- `/livox/lidar` (PointCloud2, option flag — prototype anneau rayons
  tête ; diagnostic seulement, jamais vérité opérationnelle unique) ;
- `/imu/data` + TF `mid360_link`/`d435_link`/`torso_link` depuis l'URDF ;
- `/clock` (le sim = horloge unique). Noms de frames alignés sur le
  driver réel pour consommer indifféremment sim ou robot.

### 3.5 Exemplaire physique hackathon [physique à confirmer]
- variante embarquée (pré-rev ? rev_1_0 ? quel mode_*) → détermine
  l'extrinsèque MID-360 réelle ;
- calibration réelle de la D435i (les intrinsics usine divergent de la
  spec générique) ;
- profils réels (848×480 vs 1280×720, fréquences effectives), latence
  et bruit depth (seuils de validité du scanner re-calibrés **sur
  mesure**, jamais inventés) ;
- availability du LiDAR et de l'IMU pendant le hackathon.

---

## 4. Dépendances Python (décision 3, corrigée)

**Conflit confirmé** : Open3D 0.17.0 (scanner, validé) n'est compatible
**que NumPy < 2** ; la doc officielle Open3D exige > 0.18.0 pour
NumPy 2.x. Le conteneur actuel est en numpy 1.21.5 + Open3D 0.17.0
[confirmé], tandis que rpl_deploy épingle `numpy==2.2.6`
(requirements.txt:2) → **conflit direct**.

Décisions M2 :
1. **Par défaut : NumPy < 2 dans l'image fusionnée** — la reconstruction
   existante (Open3D 0.17.0, TSDF, couleurs, métriques) est préservée ;
   `mujoco 3.17` et `onnxruntime` fonctionnent avec NumPy 1.x (à
   re-confirmer par import au build [supposé]) ;
2. requirements rpl_deploy ajustés par pin (`numpy<2`) sur la branche
   d'intégration — code rpl non modifié (l'import numpy est agnostique) ;
3. **Toute mise à niveau Open3D ≥ 0.19 (pour NumPy 2) est une décision
   séparée**, jamais un effet de bord de M2 : elle devra être validée
   par les tests de géométrie (chamfer/complétude), de couleur et de
   reconstruction bout en bout (baseline 345 tests + tests qualité
   détail), avec comparaison avant/après sur un bag réel.

---

## 5. Enveloppe de sécurité (décision 4, corrigée)

**Plus aucune valeur 0,77 m fixe.** Formule unique :

```
dégagement(point, direction) = r_obs + r_robot + 0,42   (marge intangible)
```

- `r_robot` = rayon **physique réellement mesuré** du G1 utilisé :
  0,35 m = valeur historique du 23 dof scanner [confirmé zone_route.py:19],
  **à re-mesurer sur le 29 dof rpl** (pose STAND, M5) ;
- la marge de sécurité supplémentaire reste **0,42 m**, inchangée ;
- les trois notions restent séparées : rayon physique / marge de
  sécurité / erreur de suivi (§2.4) — jamais fusionnées dans un
  seul nombre.

**Volume balayé** (ce que le planificateur doit vérifier, pas seulement
un cercle au point de passage) :
- **rotation** : disque de rayon maximal (le pelvis tourne, les
  épaules/bras balayent au-delà du rayon nominal — mesuré sur le MJCF
  en pose STAND puis en pose de marche) ;
- **translation + virage** : capsule/anneau entre pose départ et arrivée,
  élargie par l'enveloppe de suivi (§2.4) ;
- vérification : **aucun cercle de dégagement ni volume balayé
  intersecté** sur tout le segment, pas seulement aux waypoints
  (règle déjà en place côté scanner pour les segments ; étendue aux
  rotations).

Conservation : jamais de réduction silencieuse ; jamais de rayon
réduit pour rendre un parcours faisable ; toute révision de `r_robot`
passée au benchmark de marges avant activation.

---

## 6. Matrices de compatibilité (synthèse révisée)

### A. ROS
| Fonction | rpl_deploy | G1 Scanner | Adaptation |
|---|---|---|---|
| Package | aucun | `g1_recon` | intégration par éditeur d'état dans run_sim.py |
| Caméra | interne non publiée | `/camera/*` 1 repère | **deux repères optiques + extrinsèque RGB↔depth (§3.3)** |
| TF | aucune | map→camera | unicité éditeur = sim ; arbre = URDF officiel |
| /cmd_vel | absente | souscrite | injection ; **(vx, wz) uniquement, capacités mesurées** |
| Planification | — | allées holonomiques | **native, catalogue [mesuré] (§2)** |
| STAND acquisitions | — | absent | **état certifié §2.3** |
| Mains Leap | `/leap_motion/*` | — | **dev/manipulation, optionnel** |

### B. Robot et simulation
| Élément | Ancien scanner | rpl_deploy / référence | Décision |
|---|---|---|---|
| Modèle | 23 dof | 29/43 dof ; variante réelle [physique à confirmer] | 29 dof scan ; extrinsèques selon variante URDF réelle |
| Caméra | torso origine d435 rev_1_0, orientation à revalider | URDF : 2 générations (§3.2) | surcouche XML tête ; orientation validée pixel/pixel M3 |
| MID-360 | absent | absent ; orientation **dépend de la variante** | prototype optionnel flag ; non inversé présumé **interdit** |
| Locomotion | cinématique qpos | policy (vx, wz) | plan natif [mesuré] ; walker bypassé |
| Enveloppe | 0,35 fixe | à mesurer 29 dof | formule §5 ; marge 0,42 intangible |
| MuJoCo | 3.3.6 | 3.17.0 | aligner 3.17 (M2) |
| NumPy/Open3D | 1.21.5 / 0.17.0 OK | numpy==2.2.6 exigé | **numpy<2 par défaut (M2)** ; Open3D upgrade = décision séparée |

### C. Risques (delta révision 3)
| # | Risque | Mitigation |
|---|---|---|
| R14-R18 | (révision 2) holonomie déguisée ; dynamique ignorée ; sim≠matériel ; fuite manipulation ; LiDAR optimiste | cf. révision 2 |
| **R19** | Primitives cataloguées sur hypothèses de config (max_cmd) non physiques | catalogue uniquement [mesuré] ; bornes config = dimensionnement max |
| **R20** | Rotation sur place présumée réalisable → plans à demi-tours sur place irréalisables | rayon de giration mesuré ; demi-tours construits sur la primitive mesurée |
| **R21** | STAND non certifié → acquisitions floues/blancs | état STAND certifié (forces + attitude + fenêtre) avant toute acquisition |
| **R22** | numpy 2 imposé par rpl casse Open3D 0.17 | numpy<2 par défaut ; upgrade Open3D = décision séparée validée |
| **R23** | Extrinsèque MID-360 copiée de la mauvaise génération URDF | tableau §3.2 ; variante réelle identifiée avant M6 |

---

## 7. Organisation Git (décision 5, corrigée)

- **`dev/3d_reconstruction` créée immédiatement depuis main @f7d1217**
  [fait : branche locale créée, ce document y est committé] ;
- toutes les missions d'intégration (M2…M8) se déroulent sur cette
  branche — plus de report de la création à M9 ;
- `dev/manipulation` : hands/Leap/ARM_MANIP et futurs XR/teleop
  (xr_teleoperate, televuer, unitree_IL_lerobot) — aucun changement
  apporté à cette branche dans cette mission ;
- pas de fusion entre branches ; pas de push (à la décision de
  l'opérateur) ;
- M9 devient : E2E navigateur + docs + revue finale (la branche existe
  déjà).

## 8. Ordre des missions (révisé)

| Étape | Contenu | Dépend de | Critères |
|---|---|---|---|
| M2 | Image fusionnée **numpy<2** ; scanner sous MuJoCo 3.17 | — | suite 345 verte ; raycast pixel-exact ; imports mujoco/onnxruntime sous numpy 1.x ; RAM < 5 Go |
| M3 | Éditeur d'état : /clock, /tf (URDF variante retenue), /imu, **D435i deux repères + extrinsèque RGB↔depth**, LiDAR option | M2 | conformité §3.3-3.4 ; orientation caméra validée pixel/pixel ; résolutions/fréquences documentées |
| M4 | Injection /cmd_vel + arbitre manual/scan | M3 | exclusivité testée ; arrêt manette actif ; (vx, wz) seul |
| **M5a** | **Caractérisation locomotrice (§2.2)** + posture STAND certifiée (§2.3) **dont validation appuis §2.3.1** | M4 | catalogue [mesuré] avec n≥5 répétitions/essai ; dérive/arrêt/stabilisation chiffrés ; appuis validés par croisement force/contacts/efc_force, 6 cas d'appui |
| **M5b** | Planificateur natif (comparaison Dubins/lattice/allées **sur le catalogue**) + enveloppe mesurée (§5) | M5a | plans = primitives mesurées ; volume balayé vérifié par segment ; benchmark marges inchangé |
| M6 | Scènes rpl + registre + preview | M5b | changement de scène UI ; preview cohérente ; scan partiel auto métro ; **variante robot identifiée avant** |
| M7 | Reconstruction E2E + statuts qualité | M6 | recon success + quality explicite ; bag conservé ; RAM < 5 Go |
| M8 | Vérification « démarre sans manipulation » | M2 | boot sans Leap/webcam/XR ; test CI |
| M9 | E2E navigateur, docs, revue finale | M5b-M8 | critères UI ; captures ; rapport |

## 9. Points restant à valider (cumulés)
1. Comportement mj_multiRay/rendu scanner sous MuJoCo 3.17 [M2] ;
2. Imports rpl (mujoco, onnxruntime, torch) sous NumPy < 2 [M2] ;
3. Capacités réelles de la policy (§2.2) — vx/wz max, rayon de giration,
   arrêt, stabilisation, redémarrage [M5a, sim puis physique] ;
4. Orientation caméra MuJoCo ↔ URDF d435 (conventions) [M3] ;
5. Variante du G1 hackathon et extrinsèques réels D435i/MID-360
   (calibration sur mesure) [physique à confirmer, avant M6] ;
6. Profils réels du driver embarqué (848×480/1280×720, fréquences) ;
7. Généralisation de la policy aux scènes de scan (métro/objets) [M5b/M6] ;
8. RAM de la policy (torch+onnxruntime) dans le conteneur fusionné [M2] ;
9. Choix de la méthode de planification (M5b, comparaison mesurée) ;
10. Choix d'une éventuelle montée Open3D (décision séparée).
