# Checklist — sim MuJoCo à la manette physique (branche dev/teleop_min_mentor_fixes)

Jamais de `--robot` dans ces procédures. Toutes les commandes depuis la racine du worktree.

| # | Action opérateur | Commande / opération | Résultat attendu | À noter |
|---|---|---|---|---|
| 1 | Vérifier que la manette est vue | `ls /dev/input/js*` ou `python3 -c "import pygame,os;os.environ['SDL_VIDEODRIVER']='dummy';pygame.init();pygame.joystick.init();print([pygame.joystick.Joystick(i).get_name() for i in range(pygame.joystick.get_count())])"` | `/dev/input/js1` + nom "Xbox Series S\|X Controller" | device retenu (js0/js1), nom exact |
| 2 | Lancer la sim manette sur l'hôte (venv) | `~/rpl_deploy/venv/bin/python teleop_min/run.py --sim --view --condition --duration 60` (`--pad auto` = défaut, manette réelle) | fenêtre MuJoCo, `[RUN] backend=mujoco(sim) pad=auto`, `[RUN] périphériques js* ... manette retenue`, `pose OK (d=...), démarrage direct` | d au démarrage, manette retenue |
| 3 | Variante Docker (manette passée au container) | `docker compose -f teleop_min/docker/compose.yaml run --rm g1_teleop python3 teleop_min/run.py --sim --view --condition --duration 60` (compose.yaml `devices: /dev/input/js1:/dev/input/js1`, `DISPLAY`+`XAUTHORITY` actifs — test G3 M-FINAL) | idem, 0 chute | z_min, rp_max, nb événements js1 |
| 4 | Lancer le garde émulé en direct (dev) | `~/rpl_deploy/venv/bin/python teleop_min/dev/sim_garde_live.py --pad auto --view --duration 60 --vmax 10.0` (ou `--vmax 3.0` / `none`) | lignes `[LIVE]` 1/s (cmd, % bridés, kd écrêtés), bilan JSON dans `teleop_min/logs/sim_garde_live_*.json` | bilan : fallen, incl_max, gyro_max, dq_mes_max, ecart_max, arrêts émulés |
| 5 | Arrêt d'urgence manette | bouton stop (BTN_STOP) ou L2 | `[RUNTIME] arrêt manette ... -> amorti, fin` puis amorti ~1 s | événement, heure |
| 6 | Fin de run | attendre `--duration` ou Ctrl-C | `try/finally` → `shutdown()` amorti, `[RUN] FIN fallen=...` | fallen, z_min, dx |
| 7 | Run scripté de contrôle (sans manette) | `... run.py --sim --pad script --script "30:0.3,0,0" --duration 30` | fallen=False, dx ≈ 6,8 m | comparer à la référence |
| 8 | Test headless garde émulé | `~/rpl_deploy/venv/bin/python -m pytest teleop_min/tests/test_dev_sim_garde_live.py -v` | PASSED | — |

Règles : vx ∈ [0 ; 0,3] (pas de recul), vy ∈ [−0,3 ; 0,3], wz ∈ [−0,8 ; 0,8] (limits.py).
Ne JAMAIS lancer avec `--robot` sur ce PC.
