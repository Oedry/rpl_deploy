# GARDIEN_NOTES.md — Inventaire des traces « gardien / arrêt » (lecture seule)

Date : session M-D suite. Méthode : grep repo entier (deploy/, controllers/, configs,
scènes XML) + lecture des fichiers concernés. Chaque affirmation est sourcée
`fichier:ligne`. Les chemins sont relatifs à `deploy/deploy_mujoco/` sauf mention.

## 1. Le gardien existe — deux implémentations, même logique

### 1a. Contrôleur temps réel : `controllers/locomotion.py` (classe `LocomotionController`)

- Constantes gardien :
  - `controllers/locomotion.py:30` — `LIGNES_GARDIEN = [280, 300, 320, 340, 360, 380, 400]` (lignes caméra 640x480 analysées).
  - `controllers/locomotion.py:31` — `CAM_X_CROP = 0.15` (rognage horizontal avant analyse).
  - `controllers/locomotion.py:32` — `HEAD_CAM_ENABLED = os.environ.get("PAD_HEAD_CAM", "0") == "1"` (opt-in).
- Capteur = caméra **`head_camera`**, définie dans `scene/g1_29dof_freebase_local.xml:242` :
  `pos="0.06 0.0 0.45" euler="0 -0.8 -1.57" fovy="58"` (pitch ≈ -0.8 rad, caméra « gardienne »
  de la tête, montée sur torso_link). Sélectionnée via `camera_name: head_camera` dans
  `configs/rpl_lane.yaml` (commentaire : « active le stream [CAM] + le gardien d'escalier »).
  `controllers/locomotion.py:111` — `self.cam_name = config.get("camera_name", "d435i_rgb")`.
- `d_min` et seuil 0.8 m : `controllers/locomotion.py:355-362` — bande lignes 360-420,
  tiers central des colonnes (après crop), pixels valides `0.55 < d < 5.0`, `d_min = min`.
  Alerte (print seul) : `if self.d_min < 0.8 ... "[CAM] OBSTACLE <0.8m"` (lignes 358-360) ;
  reset du flag à `d_min >= 0.8` (ligne 362). **Seuil 0.8 m hardcodé, pas de config.**
- Gardien v3 « escalier » (plafond de vitesse, jamais de consigne ajoutée) :
  - calibration sol `d_flat` au démarrage : `controllers/locomotion.py:264-307`
    (`_calibrate_head_camera`, 1 s, médiane moitié centrale des colonnes ; mode
    `desactive` si >30 % invalide, `diagnostic` si d_flat uniforme, sinon `normal`).
  - estimation hauteur H par tiers (gauche/devant/droite) : `controllers/locomotion.py:364-400`
    ; `cap_vx = 0.30 if H_max >= 0.22 else 0.60` (ligne 401).
  - application : `controllers/locomotion.py:560-568` — si `escalier_actif` et
    `gardien_mode == "normal"` et non outrepasse et `target_cmd[0] > cap_vx`, alors
    `target_cmd[0] = cap_vx` (print `[GARDIEN] vx plafonné ...`).
- Déclenchement manuel du gardien : **bouton RB (BTN_RB = 5)** bascule
  `gardien_outrepasse` : `controllers/locomotion.py:20` (constante),
  `:744-747` (toggle + print). Défaut OFF (gardien armé). `STAIR_TEST` force
  l'outrepasse (`:254`, `:43`).

### 1b. Harnais pad autonome : `dev/deploy_mujoco_pad.py` (même gardien, script standalone)

- En-tête documenté : `dev/deploy_mujoco_pad.py:25-33` (d_min filtre 0.55 m, alerte
  d_min < 0.8 m ; GARDIEN v3 : calibration 1,0 s, 3 tiers, plafond 0.30/0.60,
  « jamais frein/recul, RB outrepasse »).
- Constantes : `:103-124` (`AX_L2`, `BTN_STOP`, `BTN_RB`, `LIGNES_GARDIEN`, `CAM_X_CROP`).
- Calibration : `:517-547`. Application du plafond : `:642-647`
  (`elif escalier_actif and gardien_mode == "normal" and not gardien_outrepasse
  and target_cmd[0] > cap_vx: target_cmd[0] = cap_vx`).

## 2. Mécanisme d'ARRÊT existant (boutons)

- **Bouton A (BTN_STOP = 0)** et **gâchette L2 (AX_L2 = 2, axe > 0.5)** :
  `controllers/locomotion.py:17` (`BTN_STOP = 0 # A : arrêt doux (cible -> 0)`),
  `:16` (`AX_L2 = 2`), application `:513-516` (`stop_pressed -> target_cmd[:] = 0.0`)
  et `dev/deploy_mujoco_pad.py:103-105`, `:594-597`. L'arrêt est « doux » : la cible
  passe à zéro et la **rampe (slew) découpe la vitesse** — `RATE = [3.0, 1.5, 4.0]`
  (`controllers/locomotion.py:26`), `slew_toward(self.cmd, self.target_cmd, RATE, ...)`
  (`:617`). Commentaire explicite : « PAS de cmd *= 0.5 (à-coup) ».
- **LB (bouton 4) N'est PAS un arrêt** : `BTN_CROUCH_UP = 4 # LB : remonter (+5 cm) —
  UNIQUEMENT en mode manipulation (manip_lock)` (`controllers/locomotion.py:22`,
  usage `:581-590`). En marche, LB est ignoré.
- Bouton X (BTN_FREIN = 2) : frein de station anti-dérive (ancrage monde), pas un arrêt
  d'obstacle (`:522-556`).
- En mode autonome M4.1, le **watchdog** force `target_cmd = 0` puis **stance forcée**
  (`stand=0`) après délai : `controllers/locomotion.py:470-500` (`_autonomous_tick`).

## 3. La « balle rouge » — TRACE NON TROUVÉE (faux positif)

- Aucun `sphere`/« balle » rouge dans les scènes RPL : grep repo entier (`balle`,
  `red_ball`, `sphere`) négatif hors `venv/` et textures `rico_scene.xml`.
- Les objets rougeâtres existants sont les débris de la scène démo :
  `scene/rpl_terrain_29dof_demo.xml:67-69` — `demo_debris_0..2`, `rgba="0.9 0.3 0.3 1"`.
- La boîte payload est rouge vif : `scene/rpl_terrain_29dof_payload.xml:294-295`
  (`rgba="0.95 0.15 0.10 1"`). C'est la seule « balle/boîte rouge » du harnais RPL.

## 4. Conséquence pour la tâche « segment gardien »

Le mécanisme d'arrêt PROPRE et existant est : **capteur `head_camera` → d_min (seuil
0.8 m, locomotion.py:358) + bouton A/L2 → target_cmd = 0 avec slew RATE**, puis stance
forcée comme le watchdog autonome. Le gardien v3 escalier ne fait que plafonner vx
(0.30/0.60), jamais d'arrêt à distance. Le segment d'arrêt réutilisera donc :
les constantes `LIGNES_GARDIEN`/`CAM_X_CROP`/seuil 0.8 et le chemin BTN_STOP
(target 0 + `slew_toward` RATE + stand=0), importés de `controllers/locomotion.py`
(lecture seule), déclenchés par `d_min < 0.8` sur la profondeur `head_camera`.
