# CHECKLIST_M2.md — Session robot réel (M2) : commandes exactes, dans l'ordre

CHANGEMENTS (M1.7) : fichier 100 % nouveau. Rien à écrire sur place : chaque commande est
copiée telle quelle. Prérequis : être sur la branche `dev/deplacement_jambe`, venv activé.

## 0. Préparation (PC de déploiement, réseau robot 192.168.123.99/24)

```bash
cd ~/rpl_deploy
git status --short                      # attendu : uniquement des non-suivis dans deploy/deploy_real/
source ~/rpl_deploy/venv/bin/activate
python -c "import unitree_sdk2py, cyclonedds; print('SDK OK')"   # C1 : import sans robot, aucune connexion
ping -c 2 192.168.123.99                # robot allumé et joignable AVANT --robot
```

## 1. Vérifications hors robot (régression sim, ~5 min)

```bash
cd ~/rpl_deploy/deploy/deploy_real
MUJOCO_GL=egl python test_runtime_sim.py        # P1-P4 : code retour 0 attendu (C4)
python run_real.py --backend mock --pad none --duration 2   # CI rapide
python run_real.py --backend dds --duration 5  # SANS --robot : doit refuser, aucune connexion (C6)
```

## 2. Premier contact DDS (robot allumé, zone dégagée, opérateur prêt à l'arrêt d'urgence)

```bash
cd ~/rpl_deploy/deploy/deploy_real
# 2.1 lecture seule du lowstate (aucune commande envoyée) — adapter en mode écoute
python run_real.py --backend dds --robot --iface <IFACE_ROBOT> --pad none --duration 5
# 2.2 stance réel 30 s (12 jambes pilotées par la policy, 17 moteurs tenus)
python run_real.py --backend dds --robot --iface <IFACE_ROBOT> --pad none --duration 30 \
    --log logs/M2_stance_reel.csv
```

`<IFACE_ROBOT>` = nom de l'interface réseau vers 192.168.123.99/24 (ex. `eth0`) — à remplacer,
jamais supposé.

## 3. Téléop réelle (manette branchée, identifiée — ne pas supposer le modèle)

```bash
python -c "import sys; sys.path.insert(0,'.'); from teleop import detect_gamepads; print(detect_gamepads())"
python run_real.py --backend dds --robot --iface <IFACE_ROBOT> --pad auto --duration 30 \
    --log logs/M2_teleop_reel.csv
```

## 4. Points à vérifier UNIQUEMENT sur le robot (cf. RAPPORT_PREUVE.md §delta)

- [ ] transport DDS réel : latence rt/lowstate -> obs, pertes de paquets
- [ ] fréquences réelles mesurées : policy ~50 Hz, writer ~500 Hz (vs sim déterministe)
- [ ] gains réels appliqués (kps/kds homie) lus dans les `motor_state` / comportement au démarrage
- [ ] palan (mode_pr=PR) et damping L2+R2 du robot réel
- [ ] watchdogs réels : coupure manette > 0.1 s, perte lowstate (débrancher/rebrancher)
- [ ] PREUVE SANS RECUL sur le robot : vx=-0.3 -> vx effectivement appliqué = 0 (lire lowcmd)

## 5. Arrêt d'urgence

Manette : bouton A (BTN_STOP=0) ou gâchette L2 > 0.5 -> consignes zéro immédiates.
Watchdogs automatiques : silence manette > 0.1 s, perte lowstate > 0.5 s -> stop.
