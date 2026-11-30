# M5a — Modèle de sécurité (enveloppe, appuis, transitions STAND/WALK)

Complément de `M5A_LOCOMOTION_CHARACTERIZATION.md`. Toutes les valeurs sont
mesurées sur le modèle RPL 29 DOF ou issues des tests d'intégration M5 ;
aucune valeur physique robot réel n'a été validée.

## 1. Enveloppe robot (recalculée depuis le modèle RPL)

Mesure : `integration/tools/m5a_footprint.py` →
`integration/results/m5a/footprint_report.json`. Rayon horizontal maximal
des géométries de collision autour de la base, par posture :

| Posture | Rayon mesuré |
|---|---|
| Debout (qpos0) | 0.339 m |
| Hanche roll ±0.3 rad | 0.362 m |
| Épaule roll ±0.6 rad | 0.396 m |
| Hanche pitch ±0.6 rad (balancement marche) | 0.451–0.508 m |

Décision : **ROBOT_RADIUS_M = 0.55 m** (pire cas de marche arrondi à 5 cm),
surchargable par `G1_ROBOT_RADIUS_M`. L'ancien 0.35 m ne couvrait que la
posture immobile : conservé pour l'historique du scanner mais remplacé
dans `zone_route.py` (le planificateur applique rayon + marge 0.42 m,
soit 0.97 m de dégagement au centre obstacle pendant les transits).

La marge scanner **0.42 m est inchangée** (intangible, choix projet).

## 2. Enveloppe de vitesse (PROVISOIRE)

Implémentée dans le pont M4 (`integration/ros2/m4_cmd_bridge.py`),
marquée PROVISOIRE dans `integrated_session.yaml` :

- `vx_max = 0.32 m/s` (autonome ; 0.5 stable en ligne droite mais non
  retenu en autonome — chutes E2E documentées en virage).
- `wz_max = 0.4 rad/s` (validé E4a/E4b, rotation pure).
- Cap en virage en marche : `wz <= 0.25 rad/s` quand `vx > 0`.
- Enveloppe combinée : `vx <= vx_max * (1 - 0.5 * wz/0.4)`.

Justification : deux chutes E2E mesurées hors enveloppe
(m5_sim8 : vx 0.45 + wz ±0.4 alternés, bond z 0.76→0.92 puis chute à
t≈242 s ; m5_sim9 : vx≈0.41 + wz≈0.15, chute à t≈319 s). Aucune chute
observée dans l'enveloppe depuis l'application (missions E2E 1–10).

Ces limites sont des bornes de sécurité logicielle, **pas** une
caractérisation complète du domaine stable : non validé au-delà.

## 3. Contacts et appuis

Le MJCF 29 DOF ne possède **aucun capteur <force> pied dédié** : la
détection d'appui repose sur `mjData.contact` (paires pied-sol) croisée
avec les forces de contrainte — ce sont des estimations MuJoCo, pas des
mesures capteur. Le critère d'immobilité utilisé pour autoriser la
capture est :

- pose cible atteinte (0.10 m, 10°) ET
- `stand_forced` actif (stance) ET
- 5 images consécutives alignées en temps (< 0.5 s d'écart) ET
- déplacement pelvis < 1 cm entre images ET dérive yaw < 1°.

Ces seuils (`settle` dans scan.yaml) sont mesurés sur des séquences
réelles du pont M3 ; ils n'équivalent pas à un capteur de contact
certifié — documenté comme tel.

## 4. Transitions STAND/WALK

Défaut connu (hérité, rapport d'investigation) : latch unidirectionnel
de `rpl_lane.py`, seuil 1e-3, vy du frein ignorée, `cmd_vel = 0` ne
garantit pas STAND. **Reporté à M5a profond / M5a+** pour la correction
bidirectionnelle du contrôleur natif.

Ce que M5 garantit côté intégration (mesuré) :

- Le watchdog M4 force STANCE (`stand_forced 5/5`, E6/E6c, dérive
  < 0.1 m) après expiration du flux autonome — via le mécanisme natif,
  pas en écrivant target_cmd.
- La navigation ne capture jamais en marche : capture conditionnée au
  critère d'immobilité du §3.
- L'E-stop purge la mailbox, repasse en mode manuel et force la stance
  (testé : test_m4_cmd B8, missions E2E).

Restant non résolu (M5a+) : le retour automatique WALK→STAND du
contrôleur natif en fin de commande autonome à zéro reste tributaire du
latch 1e-3 ; en pratique le pont M4 force la stance par watchdog
(5.0 s), ce qui masque le défaut en usage autonome mais ne le corrige
pas en usage manuel.

## 5. UNKNOWN reste UNKNOWN

Aucun contact volontaire avec obstacle ; zones non observées restent
hors planning (comportement historique du scanner conservé, marge 0.42
m appliquée aux obstacles connus uniquement).
