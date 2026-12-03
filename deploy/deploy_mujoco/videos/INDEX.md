# INDEX — vidéos démo RPL (hackathon, branche dev/deplacement_jambe)

CHANGEMENTS (hackathon, 100 % ADDITIF) : ce dossier `videos/` et ce fichier sont
nouveaux. Aucune scène ni harnais existant modifié (scène originale
`scene/rpl_terrain_29dof.xml` inchangée = référence/fallback). Harnais de rendu :
`dev/demo_video_headless.py` (modes pilot/video/test), scènes copies générées par
`dev/make_demo_scenes.py`. Protocole M1.5 : spawn (0,0), vx=0.6, 500 Hz, 30 s,
chute si z<0.30 ou |roll/pitch|>0.8. Encodage : mp4 h264 yuv420p 1280x720 @ 30 fps
(ffmpeg 7.0.2-static, `~/.local/bin`, installé pendant le hackathon).

## Vidéos

| vidéo | scène | caméra | durée | distance | chutes | statut |
|---|---|---|---|---|---|---|
| pilot.mp4 | rpl_terrain_29dof.xml (originale) | track | 10,03 s | +5,028 m | 0 | C1 pilote (temps de rendu 18,9 ms/frame, run 30 s ≈ 25 s wall) |
| rpl_baseline.mp4 | rpl_terrain_29dof.xml (originale) | track (3,5 m derrière, -30°) | 30,03 s | +15,339 m | 0 | C2 fallback garanti |
| rpl_enrichi.mp4 | rpl_terrain_29dof_demo.xml (débris retenus) | track | 30,03 s | +14,182 m | 0 | C3 parcours enrichi (verdict ci-dessous) |
| rpl_payload.mp4 | rpl_terrain_29dof_payload.xml (2 kg soudé) | track | 30,03 s | +13,710 m | 0 | C4 payload (verdict ci-dessous) |
| rpl_angle_lateral.mp4 | rpl_terrain_29dof_demo.xml | latérale (suivi, flanc -y, 4 m) | 30,03 s | +14,182 m | 0 | C5 multi-angles |
| rpl_angle_fixed_end.mp4 | rpl_terrain_29dof_demo.xml | large fixe fin de parcours (x=14,2, robot arrive vers la caméra) | 30,03 s | +14,182 m | 0 | C5 multi-angles |
| rpl_angle_pip.mp4 | rpl_terrain_29dof_demo.xml | track + PiP profondeur cam_front_depth 240x135 viridis | 30,03 s | +14,182 m | 0 | C5 multi-angles + PiP |
| rpl_bestof.mp4 | concat (base 10 s → enrichi → payload) | — | 70,07 s | — | 0 | C5 assemblage temps réel |

Toutes les vidéos : ffprobe = h264, 1280x720, 30 fps, yuv420p. Métriques par run
dans les `*.metrics.json` à côté de chaque mp4 (dx, zmin, rpmax, fallen, ffprobe).

## Verdict des ajouts (règle 3 : 3 runs, moyenne ≥ 12,271 m = 80 % de 15,339 m ET 0 chute)

- **Caisses 22 cm ×3 sur le chemin (papier : marche 22 cm)** : RETIRÉ — 3/3 chutes
  à t=8,9 s (pitch 0,91) sur la 1re caisse (x=4,5), dx moyen 4,472 m → FAIL.
- **Stepping stones 25 cm, entraxe 60 cm ×4 (valeurs papier)** : RETIRÉ — 3/3 chutes
  à t=12,8 s sur le 1er stone (x=6,0), dx moyen 6,268 m → FAIL.
- **Débris < 10 cm ×3 latéraux** : GARDÉ — dx moyen 14,182 m ≥ 12,271 m, 0 chute → PASS.
- **Payload 2,0 kg soudé au torso_link (equality/weld + body enfant sans joint ;
  aucun site poignet dans le modèle, seul le site `imu` existe → soudure au torse,
  documentée ; boîte 30x20x12 cm, masse 2,0 kg, sans contact)** : GARDÉ —
  dx moyen 13,710 m ≥ 12,271 m, 0 chute → PASS.

Un échec est un résultat : caisses et stepping stones retirés et documentés ici ;
le parcours enrichi retenu = scène originale + débris.

## Fichiers créés (100 % additif)

- `deploy/deploy_mujoco/dev/demo_video_headless.py` — harnais rendu vidéo headless
- `deploy/deploy_mujoco/dev/make_demo_scenes.py` — générateur des scènes copies
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo_{crates,stones,debris}.xml` — tests isolés
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo.xml` — parcours enrichi retenu (débris)
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_payload.xml` — payload 2 kg soudé
- `deploy/deploy_mujoco/videos/` — 8 mp4 + 8 metrics.json + INDEX.md

---

# SUITE M-D — segments data-driven (branche dev/deplacement_jambe)

CHANGEMENTS (suite M-D, 100 % ADDITIF) : nouvelles scènes copies dans `scene/`,
nouveau harnais `dev/rpl_segments_headless.py`, inventaire gardien
`dev/GARDIEN_NOTES.md`, 4 nouvelles vidéos + best-of v2. Aucun fichier M-D
modifié ; `deploy/deploy_real/` (M1.7) non touché. Harnais :
`dev/rpl_segments_headless.py` (importe `RplLane` + constantes gardien de
`controllers/locomotion.py` en lecture seule). Protocole M1.5 inchangé
(spawn, vx, 500 Hz, chute si z<0.30 ou |roll/pitch|>0.8) ; spawn paramétrable
pour la marche arrière. Règle 5 vérifiée : `rpl_lane.py` ne clampe pas vx
(auto-walk sur `abs(vx)>1e-3`) → vx=-0.6 transmis tel quel.

## Vidéos ajoutées

| vidéo | scène | caméra | durée | distance | chutes | statut |
|---|---|---|---|---|---|---|
| rpl_enrichi2.mp4 | rpl_terrain_29dof_demo2.xml | track | 30,03 s | +15,223 m | 0 | PASS (3 runs, moy 15,223 ≥ 12,271, 0 chute) |
| rpl_payload_front.mp4 | rpl_terrain_29dof_payload_front.xml | track | 30,03 s | +15,581 m (run vidéo ; moy 3 runs 15,162) | 0 | PASS (2 kg soudé DEVANT torso) |
| rpl_backward_stairs.mp4 | rpl_terrain_29dof_demo.xml, spawn (2,7 ; -2,0 ; 1,53) | track | 30,03 s | -17,27 m | 0 | PASS (5 marches franchies en arrière, z 1,53→0,74) |
| rpl_gardien_stop.mp4 | rpl_terrain_29dof_wall_flat.xml (mur 0,8 m en x=6) | track + PiP depth head_camera | 20,03 s | arrêt x=5,59 m | 0 | PASS (d_min<0,8 → BTN_STOP, stance 8,7 s) |
| rpl_bestof_v2.mp4 | concat : pilot 10 s → enrichi2 → payload front → arrière escaliers → gardien stop | — | 120,17 s | — | 0 | assemblage v2 |

## Verdicts des segments (règle 4 : 3 runs, ≥ 80 % réf, 0 chute)

- **Payload 2,0 kg à l'AVANT** (boîte soudée pos +0,30 0 0,20 devant torso_link ;
  pas de site poignet dans le modèle, soudure au torso comme M-D, documenté) :
  GARDÉ — moy 15,162 m ≥ 12,271 m, 0 chute → PASS.
- **Marche arrière sur escaliers** (bidirectionnel, prouvé papier ; spawn après la
  rangée d'escaliers, vx=-0,6, 30 s) : GARDÉ — dx=-17,276 m, 0 chute, 3/3 ;
  les 5 marches (0,75→0,15 m) sont descendues en arrière (z monotone 1,53→0,74
  sur x 2,7→0,7, y≈-2,1) → PASS.
- **Mur, policy seule** (mur 0,8 m en x=6, hauteur choisie bien au-delà des
  30 cm max du papier, vx=0,6, 20 s) : 3/3 runs, robot ralenti à ~0,19 m/s à
  l'approche, poussée/piétinement stable contre le mur (x final 6,006 = face
  du mur), 0 chute, PAS d'arrêt autonome propre (pas de stance 5 s) → NON
  inclus en vidéo, documenté comme donnée.
- **Segment gardien** (mécanisme EXISTANT réutilisé, voir GARDIEN_NOTES.md :
  d_min sur head_camera, seuil 0,8 m de controllers/locomotion.py:358, puis
  BTN_STOP (A) simulé → target 0 + slew RATE, puis stance forcée stand=0 comme
  le watchdog autonome) : GARDÉ — 3/3 arrêts déclenchés à d_min≈0,80 m
  (x=5,478), arrêt final x=5,594 m (0,36 m du mur), stance 8,7 s ≥ 5 s,
  0 chute → PASS. Le gardien ne fait que réduire les consignes.
- **Terrain enrichi v2 (demo2)** : pente 20° RETIRÉE (bloque ~8 s, dx 10,16 m)
  et volée de marches 30 cm RETIRÉE (chute x=11,72 m, 3/3) — obstacles fautifs
  documentés dans les commentaires XML ; version retenue GARDÉE : 4 stepping
  stones 25 cm / trous 60 cm (hauteur 0,15 m ; 0,30 m → chute mesurée) +
  5 débris/boîtes 10-25 cm + 3 débris démo originaux → moy 15,223 m, 0 chute →
  PASS.

## Fichiers créés (suite M-D, 100 % additif)

- `deploy/deploy_mujoco/dev/GARDIEN_NOTES.md` — inventaire gardien sourcé
- `deploy/deploy_mujoco/dev/rpl_segments_headless.py` — harnais segments (test/video, spawn, vx<0, --guardian-stop)
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_payload_front.xml` — payload 2 kg devant
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_wall.xml` — démo + mur (test policy seule)
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_wall_flat.xml` — base + mur (segment gardien)
- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo2.xml` — terrain enrichi v2 retenu
- `deploy/deploy_mujoco/videos/rpl_{enrichi2,payload_front,backward_stairs,gardien_stop}.mp4` + metrics.json + `rpl_bestof_v2.mp4`

---

# M-D3 — couverture de toute la largeur praticable (demo3)

CHANGEMENTS (M-D3, 100 % ADDITIF) : `scene/rpl_terrain_29dof_demo3.xml` = COPIE de
demo2 + obstacles répartis sur toute la bande praticable (bande principale
y ∈ [-1,2 ; +2,5] × x ∈ [0 ; 15,5], couloir arrière y ∈ [-2,6 ; -1,4] × x ∈ [-14 ; 2,5]
pour le spawn marche arrière). Chaque ajout documenté en en-tête XML. Vidéos
`rpl_enrichi3.mp4` (track), `rpl_enrichi3_lateral.mp4` (latéral, harnais M-D
`demo_video_headless.py --cam lateral`), `rpl_backward_demo3.mp4`, best-of v3.

## Vidéos ajoutées

| vidéo | scène | caméra | durée | distance | chutes | statut |
|---|---|---|---|---|---|---|
| rpl_enrichi3.mp4 | rpl_terrain_29dof_demo3.xml | track | 30,03 s | +14,703 m | 0 | PASS (3 runs, moy 14,703 ≥ 12,271, 0 chute) |
| rpl_enrichi3_lateral.mp4 | rpl_terrain_29dof_demo3.xml | latéral | 30,03 s | +14,703 m | 0 | même run, angle latéral |
| rpl_backward_demo3.mp4 | rpl_terrain_29dof_demo3.xml, spawn (2,7 ; -2,0 ; 1,53) | track | 30,03 s | -18,684 m | 0 | PASS arrière (escaliers + couloir couvert franchis) |
| rpl_bestof_v3.mp4 | concat : pilot 10 s → enrichi3 → payload front → arrière demo3 → gardien stop | — | 120,17 s | — | 0 | remplace enrichi2/arrière-demo dans la séquence |

## Obstacles fautifs retirés un à un (mesures, documentés en commentaire XML)

- `demo2_box_0` (3,5 ; +0,49) : chute t=8,0 s, x=3,60/y=0,70, 3/3 (robot dévié dessus).
- `demo2_box_1` (4,8 ; +0,58 ; h 0,15 m) : chute t=10,0 s, x=5,02/y=0,55, 3/3.
- `demo3_stone_5` (7,5 ; +1,5) : chute t=15,7 s, x=7,67/y=1,62, 3/3.
- `demo3_back_box_0` (-2,5 ; -2,0 ; h 0,15 m, couloir arrière) : chute arrière t=9,6 s,
  x=-2,80, 3/3 (boîte heurtée en marche arrière).

## Version retenue (PASS avant ET arrière)

Bande principale : 8 stepping stones 25 cm (h 0,15 m) répartis y -0,9..+1,8,
8 caisses 10-25 cm (h > 0,15 m placées à |y| ≥ 0,5 — caisse 22 cm sur le chemin =
chute mesurée M-D), 6 débris < 10 cm, pente 20° en fin de parcours (x 14,05..15,55,
largeur partielle) + les ajouts demo2 retenus restants. Couloir arrière :
6 stepping stones + 2 caisses + 3 débris. Verdicts : avant 14,703 m / 0 chute ;
arrière -18,684 m / 0 chute (escaliers descendus z 1,53→0,72, pierres du couloir
franchies), 3 runs déterministes chaque fois.

## Fichiers créés (M-D3, 100 % additif)

- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo3.xml`
- `deploy/deploy_mujoco/videos/rpl_{enrichi3,enrichi3_lateral,backward_demo3}.mp4` + metrics.json + `rpl_bestof_v3.mp4`

---

# M-D4 — parcours-gauntlet à barrières PLEINE LARGEUR (le robot franchit, pas évite)

CHANGEMENTS (M-D4, 100 % ADDITIF) : `scene/rpl_terrain_29dof_demo4.xml` = COPIE de la
scène ORIGINALE rpl_terrain_29dof.xml + succession de barrières pleine largeur
y ∈ [-5,5 ; +9,0] (largeur justifiée par la dérive mesurée : runs M-D3/M-D4, y max
observé +8,3 / -5,5, + marge ; barrières placées à x ≥ 7,5 où le sol est libre sur
toute la bande, les structures originales occupant x 1,25..6,65 / y ≤ -1,25).
Débris isolés du slalom retirés ; 3 débris <10 cm soudés sur le chemin direct.

## Vidéos ajoutées

| vidéo | scène | caméra | durée | distance | chutes | statut |
|---|---|---|---|---|---|---|
| rpl_gauntlet.mp4 | rpl_terrain_29dof_demo4.xml | track | 40,03 s | +13,253 m | 0 | PASS (3 runs 30 s : moy 12,778 ≥ 12,271, 0 chute) |
| rpl_gauntlet_lateral.mp4 | idem | latéral | 40,03 s | +13,253 m | 0 | même run, angle latéral |
| rpl_gauntlet_pip.mp4 | idem | track + PiP depth cam_front_depth | 40,03 s | +13,253 m | 0 | option PiP |
| rpl_backward_demo4.mp4 | demo4, spawn (2,7 ; -2,0 ; 1,53), vx=-0,6 | track | 30,03 s | -17,887 m | 0 | PASS arrière (escaliers + couloir franchis) |
| rpl_bestof_v4.mp4 | concat : pilot 10 s → gauntlet 40 s → payload front → arrière demo4 → gardien stop | — | 130,17 s | — | 0 | séquence v4 |

## Barrières (toutes pleine largeur, dimensions papier uniquement)

| barrière | x | spec | franchie (3 runs) | y sortie |
|---|---|---|---|---|
| B1 seuil 22 cm | 7,50..7,80 | marche papier inf (22-30 cm ; volées 3x25/2x25/2x22 = blocage ou chute mesurés) | oui | 0,11 m |
| B2 stepping stones | 9,00 / 9,85 | plots 25 cm, trou 60 cm en x, rangées y tous les 0,30 m, h 0,10 m | oui | -1,03 m |
| B3 mur de caisses 20 cm | 11,50 | 24 caisses contiguës 0,60 m, h 0,20 m (papier 10-25 cm) | oui | -0,99 m |
| B4 pente 20° | 12,50..14,00 | pleine largeur, gain ~0,51 m | oui (robot dessus en fin de run 40 s, z 0,90) | -0,66 m |

Dérive y du run retenu : y ∈ [-1,09 ; +0,57] — AUCUN contournement par le bord
(les runs intermédiaires où le robot contournait par y=+8,3 ou -5,5 ont conduit à
l'élargissement de la bande à [-5,5 ; +9,0]).

## Ajustements mesurés (documentés en en-tête XML)

- B1 : volée 3x25 cm → blocage sur 2e marche ; 2x25 cm → chute 1re marche (t=11,8 s) ;
  2x22 cm → chute au désamorçage (t=9,1 s) ; retenu : seuil unique 22 cm pleine largeur.
- B2 : h 0,15 m avec trous 60 cm en y → chutes x=9,62 et x=9,95 (3/3) ; retenu :
  h 0,10 m, rangées y contiguës (0,30 m), 2 rangées x.
- B4 : pente raccourcie (2,0 m → 1,5 m) après chute latérale au bord (t=26,2 s, 3/3).
- Couloir arrière : pierres 0,85 m en y h 0,15 m → chute arrière x=-4,85 (t=13,5 s) ;
  caisses h 20 cm → chute arrière x=-8,60 (t=19,3 s) ; retenus : pierres 0,30 m h
  0,10 m et caisses h 0,10 m.

## Fichiers créés (M-D4, 100 % additif)

- `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo4.xml`
- `deploy/deploy_mujoco/videos/rpl_{gauntlet,gauntlet_lateral,gauntlet_pip,backward_demo4}.mp4` + metrics.json + `rpl_bestof_v4.mp4`

---

# M5 — A/B homie vs fastsac (lane téléop candidate, sim MuJoCo)

CHANGEMENTS (M5-fastsac, 100 % ADDITIF) : nouveau modèle
`policies/fastsac_g1_29dof.onnx` (copie de /tmp/inspect_onnx, md5
4ce09b25a709fe26898037d4380cef32), nouvelle lane
`deploy/deploy_real/policy_fastsac.py` (contrat 100 dims sourcé depuis
amazon-far/holosoma holosoma_cpp : config/inference/g1-29dof-loco.yaml:87-119,
src/observation.cpp:11,48, src/locomotion_policy.cpp:24-29,52-60,
src/policy.cpp:178-180,197,224,247,332, src/controller.cpp:131,148),
nouveau script A/B `deploy/deploy_real/test_ab_fastsac.py`, et dans
`deploy/deploy_real/run_real.py` seul ajout du choix `--lane fastsac`
(homie reste la lane par défaut). Aucun fichier existant autrement modifié.
Protocole A/B : 3 runs x 30 s, spawn (0,0), vx=0.5, scène rpl_terrain_43dof.xml,
clamps téléop runtime inchangés (vx∈[0,0.5], vy∈±0.4, wz∈±0.8) + tests ciblés
3 runs x 20 s (vy=+0.4, wz=+0.8, vx=0.1, vx=0.3). Résultats dans
`deploy/deploy_real/logs/summary_AB_fastsac.json` et `ab_fastsac_console.txt`.

## Vidéos ajoutées (meilleur run = run0, runs déterministes identiques)

| vidéo | lane | figure | durée | dx | chutes | statut |
|---|---|---|---|---|---|---|
| fastsac_ab_homie_main_run0.mp4 | homie | vx=0.5 x30 s | 30 s | +16,21 m | 0 | référence (lane défaut) |
| fastsac_ab_fastsac_main_run0.mp4 | fastsac | vx=0.5 x30 s | 30 s | +13,40 m | 0 | candidat, 0 chute |

Verdict A/B détaillé dans le rapport de mission (rotation wz=0.8 : homie chute
3/3 à t≈11 s, fastsac 0 chute, dyaw +14,03 rad ; latéral vy=0.4 : fastsac
+4,22 m sans dérive vs homie dérive dx -5,80 m ; basse vitesse vx=0.1 : fastsac
avance (+0,89 m) vs homie immobile).

---

# M5-P6 — complément A/B fastsac (protocole P6 exact + sessions manette 90 s)

CHANGEMENTS (M5-P6, 100 % ADDITIF) : nouveau script
`deploy/deploy_real/test_ab_fastsac_p6.py` (latéral vy=+0.4 10 s, rotation wz=+0.8 10 s,
vx=0.1 et vx=0.3 sur 30 s, 3 runs/lane) + `deploy/deploy_real/analyze_p6pad.py`.
Sessions manette 90 s `--view --condition on` (run_real.py, scène 43dof) :
`P6pad_{fastsac,homie}_{sim,real}` — "sim" = grille scriptée (pad physique occupé,
inputs simulés selon consigne), "real" = vraie manette Xbox Series S|X (/dev/input/js1,
js0 = souris ILIT2901 rejetée ; entrées réelles reçues t≈10-23 s, vx_raw max +0,5,
vy_raw ±0,4, vx_raw min 0,0). Résultats : `logs/summary_AB_fastsac_p6.json`,
`logs/summary_P6pad.json`, consoles `P6pad_*_console.txt`.
Vérif lane défaut après changements : `logs/P6_verif_homie_finale.csv` (30 s vx=0.5,
0 chute, z_min 0.696).

## Vidéos ajoutées (sessions manette 90 s, caméra track, 10 fps)

| vidéo | lane | pad | résultat |
|---|---|---|---|
| p6_pad_fastsac_sim.mp4 | fastsac | grille simulée | 0 chute, z_min 0.719, 39 % immobile |
| p6_pad_fastsac_real.mp4 | fastsac | Xbox réelle (js1) | 0 chute, z_min 0.569, 85 % immobile |
| p6_pad_homie_sim.mp4 | homie | grille simulée | CHUTE t=32,4 s (après rotation wz=0.8) |
| p6_pad_homie_real.mp4 | homie | Xbox réelle (js1) | CHUTE t=18,4 s (pendant input vx≈0.5) |

Pas de recul possible : vx_cmd min = 0.000 sur les 4 sessions (0 frame < 0), tentative
vx=-0.5 scriptée clampée à 0.
