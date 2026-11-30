# M5a — Caractérisation de la locomotion G1 (mesures)

Date : 30/11/2026. Modèle : rpl_terrain_29dof.xml (MuJoCo 3.17.0), politique
ONNX RPL inchangée, gains PD inchangés, pont M4 actif (commandes via
/cmd_vel arbitré). Batterie : `integration/ros2/m5a_characterization.py`
(scripts de source commandée : `m5a_scripted_source.py`) exécutée dans le
conteneur g1_scan:m2, résultats bruts dans `integration/results/m5a/`.

## Conditions de test

- 5 répétitions par expérience, simulation déterministe (résultats identiques
  entre répétitions, std = 0 attendu et observé).
- Horloge : temps simulé MuJoCo. RTF mesuré de 2.7 (batterie seule,
  sans rendu caméra) à ~0.3 (mission E2E complète avec caméra 1280x720).
- Chute définie par : hauteur pelvis < 0.5 m (critère identique au walker).

## Résultats (moyennes sur 5 répétitions)

| Expérience | Commande | Résultat mesuré |
|---|---|---|
| E1a marche avant | vx = 0.15 m/s | vitesse réelle 0.111 m/s (ratio 0.737) |
| E1b marche avant | vx = 0.30 m/s | vitesse réelle 0.248 m/s (ratio 0.828) |
| E1c marche avant | vx = 0.50 m/s | vitesse réelle 0.426 m/s (ratio 0.851), 0 chute |
| E3 marche arrière | vx = -0.15 m/s | ratio 0.917 |
| E4a rotation sur place | wz = +0.4 rad/s | ratio 1.002 — VALIDÉE |
| E4b rotation sur place | wz = -0.4 rad/s | ratio 0.984 — VALIDÉE |
| E5 arc (combo) | vx 0.3 + wz 0.2 | ratio_vx 0.698, ratio_wz 0.981 |
| E2a arrêt depuis 0.15 | cmd 0 | dérive 0.097 m, stabilisation 0.3 s |
| E2b arrêt depuis 0.30 | cmd 0 | dérive 0.166 m, stabilisation 1.09 s |
| E2c arrêt depuis 0.50 | cmd 0 | dérive 0.231 m, stabilisation 0.94 s |
| E2d arrêt depuis -0.15 | cmd 0 | dérive 0.084 m, stabilisation 0.76 s |
| E6 watchdog → STAND | perte flux | dérive 0.001 m, STAND forcé 5/5 |
| E6c reprise après watchdog | vx 0.15 | ratio 0.738, STAND forcé 5/5 |
| E7 endurance 60 s | vx = 0.20 m/s | ratio 0.735, aucune chute |

Aucune chute sur l'ensemble de la batterie (z_min = 0.711 m, pelvis debout
~0.76 m).

## Conclusions

1. **Rotation sur place validée** (E4a/E4b, ratio ≈ 1.0 à wz = 0.4 rad/s).
   Le planificateur M5c peut donc utiliser des rotations sur place à
   wz <= 0.4 rad/s.
2. **Gain vitesse non trivial** : vx réel ≈ 0.74–0.85 × vx commandé. Le
   suivi de trajectoire doit partir de la vitesse réelle, pas de la
   commande (fait : `CmdVelMotionAdapter` boucle sur la pose).
3. **Dérive d'arrêt non nulle** : jusqu'à 0.23 m après un arrêt depuis
   0.5 m/s. La tolérance d'arrêt du planificateur doit intégrer cette
   dérive (tolérance waypoint 0.10 m atteignable uniquement en arrivant
   lentement ; les waypoints de transit sont visés à 0.10 m après
   décélération naturelle du follower).
4. **vx = 0.5 stable en ligne droite** mais deux chutes E2E documentées en
   virage (voir M5A_SAFETY_MODEL.md) : la limite PROVISOIRE du pont M4
   reste vx_max = 0.32 m/s en autonome jusqu'à caractérisation combinée
   plus fine.
5. **Endurance** : 60 s de marche continue à 0.2 m/s sans dérive
   d'attitude significative.

## Limites

- Batterie menée en temps simulé avec scripts de commande déterministes ;
  les répétitions identiques (std = 0) reflètent le déterminisme MuJoCo,
  pas une variance mesurée du système réel.
- Contacts : les expériences utilisent mjData.contact (aucun capteur
  <force> pied dédié dans le MJCF 29 DOF) — voir M5A_SAFETY_MODEL.md.
- Les combinaisons vx+wz au-delà de l'enveloppe PROVISOIRE du pont M4
  (cap wz 0.25 rad/s en virage en marche, vx reduit en fonction de wz)
  n'ont pas été caractérisées au-delà de E5 : non validé.
