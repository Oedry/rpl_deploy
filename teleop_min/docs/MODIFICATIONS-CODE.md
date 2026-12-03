# teleop_min — modifications de code à faire (mode `--robot`)

Équipe Oedry · G1 · 03/12/2026
Base : `Oedry/rpl_deploy`, branche `dev/teleop_min_docker`, commit `15bc6d4`, dossier `teleop_min/`.
Les numéros de ligne renvoient à ce commit.

Ordre conseillé : §1 à §8 sont **bloquants** (le robot tombe ou n'est plus commandé), §9 à §13 sont à faire
ensuite. §14 = intégration du garde-fou des mentors. §15 = tests à ajouter pour prouver chaque correction.

---

## 1. PD appliqué deux fois — `runtime.py:193-202`

**Problème.** Le writer calcule `tau = kp·(cible−q) − kd·dq` et envoie **aussi** `q = cible`, `kp`, `kd`. Le driver
moteur calcule `kp·(q_des−q) + kd·(dq_des−dq) + tau` → PD doublé. La sim (`adapter_mujoco.write_cmd`, l. 98-106)
n'applique que `tau` : elle ne voit pas le doublement.

**Modification** (option recommandée : PD dans le moteur, comme `g1_low_level_example.py`) :

```python
# runtime.py — writer 500 Hz
cmd = make_lowcmd()
cmd["q"]  = self.target.astype(np.float32)
cmd["dq"] = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
cmd["tau"] = np.zeros(G1_NUM_MOTOR, dtype=np.float32)   # plus de PD calculé côté PC
cmd["kp"] = self.kps.astype(np.float32)
cmd["kd"] = self.kds.astype(np.float32)
cmd["mode_machine"] = int(state.get("mode_machine", 0))
```

**Et dans la sim**, appliquer exactement la loi du moteur à partir de la commande, pas un `tau` précalculé :

```python
# adapter_mujoco.py — write_cmd()
q  = self.d.qpos[self.mapping.qpos_adr]
dq = self.d.qvel[self.mapping.dof_adr]
tau = (np.asarray(cmd["kp"]) * (np.asarray(cmd["q"]) - q)
       + np.asarray(cmd["kd"]) * (np.asarray(cmd["dq"]) - dq)
       + np.asarray(cmd["tau"]))
# + clip ctrlrange, puis d.ctrl[self.ctrl_idx] = tau
```

Pour garder le PD à 500 Hz en sim : stocker la dernière commande dans `write_cmd` et recalculer `tau` à chaque
`mj_step` dans `advance()` (le moteur réel recalcule son PD bien plus vite que 500 Hz).

---

## 2. Commande « tenue » à couple nul — `runtime.py:204-206` et `253-256`

**Problème.** Sans lowstate, `_hold_lowcmd()` envoie `mode=1`, `kp=kd=tau=0`, `q=target` (zéros au démarrage) :
moteurs actifs sans couple. C'est le premier message envoyé au robot.

**Modification.**
- Avant le premier lowstate : **ne rien publier** (attendre, avec un délai max au-delà duquel on abandonne).
- Lowstate perdu en cours de route : commande d'**amorti**, puis arrêt.

```python
# backend.py
def make_damping_cmd(kd=3.0) -> dict:
    cmd = make_lowcmd()                       # q=dq=tau=kp=0
    cmd["kd"] = np.full(G1_NUM_MOTOR, kd, dtype=np.float32)
    return cmd

# runtime.py — remplacer l'appel à _hold_lowcmd()
if not lowstate_ok:
    if self.tick == 0 or not self._started:
        self.backend.advance(cfg.write_dt)    # rien n'est publié tant qu'on n'a pas d'état
        continue
    self.backend.write_cmd(make_damping_cmd())
    if held > cfg.lowstate_hold_s:
        self._event("LOWSTATE PERDU -> amorti, fin", now)
        break
```

Supprimer `_hold_lowcmd()`.

---

## 3. Base de temps — `adapter_dds.py:93`, `runtime.py:132-140`

**Problème.** `t = lowstate.tick / 1000` = temps depuis l'allumage du robot, comparé à `duration_s` en absolu →
`now >= t_end` vrai dès le premier lowstate.

**Modification.** Temps relatif au lancement du runtime, horloge monotone en réel :

```python
# adapter_dds.py — read_state()
"t": time.monotonic(),

# runtime.py — run()
t0 = None
while True:
    state = self.backend.read_state()
    raw_t = float(state["t"]) if state is not None else None
    if raw_t is not None and t0 is None:
        t0 = raw_t
    now = (raw_t - t0) if (raw_t is not None and t0 is not None) else self.tick * cfg.write_dt
    if now >= duration_s:
        break
```

En sim, `d.time` part de 0 : comportement inchangé.

---

## 4. Pas de montée progressive — `runtime.py:183-189`

**Problème.** Tick 0 : `target = default_angles` immédiatement, depuis n'importe quelle pose.

**Modification.** Phase de montée de 3 s (interpolation linéaire depuis la pose **mesurée** au premier lowstate),
consignes de vitesse forcées à zéro pendant la montée, politique appelée seulement après :

```python
RAMP_S = 3.0
if self.q_start is None:
    self.q_start = q.copy()
if now < RAMP_S:
    a = now / RAMP_S
    self.target[:] = (1 - a) * self.q_start + a * self.policy.lane.default_angles
    self.cmd[:] = 0.0
elif not self._policy_started:
    self.policy.reset(state, self.cmd)
    self._policy_started = True
elif self.tick % decim == 0:
    self.target[:] = self.policy.step(state, self.cmd)
```

Ajouter aussi une **phase de stabilisation** (1–2 s à vitesse nulle, politique active) avant d'accepter la manette.

---

## 5. Contrôleur Unitree non relâché — `adapter_dds.py`, `DDSBackend.__init__`

**Problème.** Aucun appel à `MotionSwitcherClient` : si la marche Unitree tourne, deux contrôleurs écrivent sur
les mêmes moteurs.

**Modification** (reprise de `example/g1/low_level/g1_low_level_example.py:89-97`, avant de créer le publisher) :

```python
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

msc = MotionSwitcherClient(); msc.SetTimeout(5.0); msc.Init()
for _ in range(10):
    status, result = msc.CheckMode()
    if status == 0 and not result.get("name"):
        break
    msc.ReleaseMode()
    time.sleep(1.0)
else:
    raise RuntimeError("[DDS] mode Unitree toujours actif après ReleaseMode : refus de démarrer")
```

Vérifier aussi avant le premier envoi qu'**aucun autre programme ne publie déjà sur `rt/lowcmd`**.

---

## 6. Sortie propre et arrêt d'urgence — `run.py`, `runtime.py`, `teleop.py`

**Problème.** Aucun gestionnaire de signaux ni `try/finally` : Ctrl-C, exception ou fin de `--duration` →
plus aucune commande. Le bouton A / L2 de la manette ne fait que mettre les vitesses à zéro.

**Modification.**

```python
# run.py
import signal
stop = {"flag": False}
def _on_signal(signum, frame):
    stop["flag"] = True
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, _on_signal)
rt.stop_flag = stop

try:
    stats = rt.run(args.duration)
finally:
    rt.shutdown()      # amorti ~1 s, même sur exception
    rt.close()
    teleop.close()

# runtime.py
def shutdown(self, duree=1.0):
    if not hasattr(self.backend, "write_cmd"):
        return
    fin = time.monotonic() + duree
    while time.monotonic() < fin:
        self.backend.write_cmd(make_damping_cmd())
        time.sleep(self.cfg.write_dt)
```

Dans la boucle : `if self.stop_flag["flag"]: break`.

**Arrêt d'urgence télécommande Unitree (L2+B)** : décoder `lowstate.wireless_remote` (octets 2-3 = boutons,
bit 5 = L2, bit 9 = B ; décodeur de référence : `unitree_rl_gym/deploy/deploy_real/common/remote_controller.py`),
l'exposer dans `read_state()` (`"remote_keys": int`), et dans le runtime : L2+B → `break` + `shutdown()`, sans
reprise possible.

**Bouton d'arrêt manette** : en faire un vrai arrêt (amorti + fin), pas seulement des consignes à zéro, ou
ajouter un second bouton dédié.

---

## 7. Détection de chute inopérante en réel — `adapter_dds.py:94`, `runtime.py:216-224`, `gardien.py`

**Problème.** `base_pos = [0,0,0]` en DDS → `z = 0 < FALL_Z` en permanence. Et la chute n'est que journalisée.

**Modification.**
- Critère de chute **sans `z`** en réel : inclinaison depuis le quaternion IMU + gyro.

```python
roll, pitch, _ = quat_to_rpy(state["base_quat"])
gyro = np.linalg.norm(state["imu_gyroscope"])
if abs(roll) > FALL_RP or abs(pitch) > FALL_RP or gyro > 6.0:
    self._event("CHUTE -> amorti", now)
    break            # puis shutdown() par le finally
```

- Ne tester `z` que si le backend le fournit réellement (ajouter `"has_base_pos": False` dans l'état DDS).
- `gardien.py` : même correction (ne pas utiliser `z` quand il n'est pas mesuré), sinon `--gardian` bloque tout.

---

## 8. Perte du lowstate non détectée — `adapter_dds.py:88-91`

**Problème.** `read_state()` renvoie indéfiniment le dernier message reçu.

**Modification.**

```python
LOWSTATE_TIMEOUT = 0.05   # s

def read_state(self):
    s = self._lowstate
    if s is None or time.monotonic() - self._lowstate_t > LOWSTATE_TIMEOUT:
        return None
    ...

def _on_lowstate(self, msg):
    self._lowstate = msg
    self._lowstate_t = time.monotonic()      # monotonic, pas time.time()
```

Le callback DDS tourne dans un autre thread : protéger `_lowstate` / `_lowstate_t` par un `threading.Lock`.

---

## 9. Vitesses — `runtime.py:45-50`, `teleop.py` (`STICK_VX`), `gamepad_conditioning.py` (`CLAMP`)

Bornes hackathon G1 : `vx ≤ 0,3 m/s`. Mettre `vx_max = 0.3` (et `vy` à ±0,3) **aux trois endroits** (ou une seule
constante importée partout) pour que manette, conditionneur et runtime restent cohérents.

## 10. Cadence — `adapter_dds.py:121-122`

`time.sleep(dt)` après le calcul → période = 2 ms + calcul. Cadencer sur une échéance :

```python
def advance(self, dt):
    self._next = (self._next or time.monotonic()) + dt
    retard = self._next - time.monotonic()
    if retard > 0:
        time.sleep(retard)
    else:
        self._overruns += 1                # à journaliser ; si fréquent : problème
        self._next = time.monotonic()
```

Journaliser la période max et le nombre de dépassements dans les stats de fin. Si l'inférence ONNX dépasse
régulièrement 2 ms, la faire tourner dans un thread séparé à 50 Hz et garder le writer 500 Hz indépendant.

## 11. `eval()` sur les métadonnées ONNX — `policy_fastsac.py:97-99`

Remplacer par `ast.literal_eval(meta["kp"])` (idem `kd`, `dof_names`). Vérifier aussi les bornes des gains lus
(ex. `0 < kp < 300`, `0 ≤ kd < 20`) et refuser de démarrer sinon.

## 12. Mode et `mode_pr` dans la commande — `adapter_dds.py:108-118`

OK en l'état (`mode_pr = 0`, `mode_machine` recopié, CRC). À garder tel quel après les modifications ; vérifier que
`mode_machine` est bien relu **à chaque cycle** depuis l'état frais (pas une valeur figée au démarrage).

## 13. Compatibilité (si exécution sur le PC embarqué du G1, Ubuntu 20.04 / Python 3.8)

- Ajouter `from __future__ import annotations` en tête de `policy_fastsac.py`, `teleop.py`, `gardien.py`,
  `gamepad_conditioning.py` (sinon `dict | None`, `list[dict]` plantent à l'import).
- `requirements.txt` : `numpy==2.2.6` exige Python ≥ 3.10 → prévoir un `requirements-py38.txt`.
- Docker : `fastdds_udp.xml` / `FASTRTPS_DEFAULT_PROFILES_FILE` / `ROS_DOMAIN_ID` sont sans effet sur
  `unitree_sdk2py` (CycloneDDS). Le domaine est celui de `ChannelFactoryInitialize(0, iface)`. `--iface` doit être
  l'interface en 192.168.123.x (vérifier avec `ip -br a`).

---

## 14. Intégration du garde-fou des mentors (`garde_bas_niveau.py`)

Exigé pour tout bas niveau sur nos robots. Il remplace le publisher `rt/lowcmd` de `DDSBackend` et couvre déjà une
partie des §2, 5, 6, 7, 8 (amorti sur Ctrl-C/SIGTERM/SIGHUP, L2+B, perte de lowstate, programme figé, chute,
NaN, autre publieur, températures, batterie ; refus si mode Unitree actif). Les corrections ci-dessus restent
nécessaires pour la sim et la logique interne.

```python
# adapter_dds.py — DDSBackend
from garde_bas_niveau import Garde

def __init__(self, network_interface=""):
    ChannelFactoryInitialize(0, network_interface)
    self.garde = Garde("g1", vitesse_cible_max=None)   # politique RL : accord mentor requis
    self.garde.demarrer()

def read_state(self):
    if not self.garde.actif():
        return None
    s = self.garde.etat()
    ...

def write_cmd(self, cmd):
    c = self.garde.nouvelle_commande()
    for i in range(G1_NUM_MOTOR):
        m = c.motor_cmd[i]
        m.mode = 1
        m.q, m.dq = float(cmd["q"][i]), float(cmd["dq"][i])
        m.kp, m.kd, m.tau = float(cmd["kp"][i]), float(cmd["kd"][i]), float(cmd["tau"][i])
    self.garde.envoyer(c)          # CRC, mode_machine, bornes : faits par le garde

def close(self):
    self.garde.fermer()
```

Le runtime s'arrête quand `garde.actif()` devient faux. Les gains de la politique (lus dans l'ONNX) doivent rester
sous `kp_max` du garde pour le G1 ; sinon le garde les écrête : à vérifier et discuter avec les mentors (la raison
d'arrêt et le bilan sont affichés en fin de run).

---

## 15. Tests à ajouter (headless, sans robot)

1. **Parité sim/réel de la commande** : un `FakeDDSBackend` qui enregistre les `LowCmd` envoyés ; vérifier que la
   loi moteur `kp·(q−q̂)+kd·(dq−dq̂)+tau` donne le même couple que celui appliqué par `adapter_mujoco` (§1).
2. **Démarrage sans lowstate** : aucun message publié avant le premier état (§2).
3. **Temps** : état factice avec `tick = 3 600 000` → la boucle tourne bien `--duration` secondes (§3).
4. **Montée** : partir d'une pose accroupie → `max |Δtarget|` par tick < 0,01 rad pendant la montée (§4).
5. **Signaux** : SIGINT / SIGTERM / SIGHUP pendant la marche → commandes d'amorti puis fin (§6).
6. **L2+B** : `wireless_remote` factice avec bits 5 et 9 → arrêt immédiat (§6).
7. **Chute** : quaternion incliné de 1 rad → arrêt + amorti, sans dépendre de `z` (§7).
8. **Lowstate figé** : plus de callback pendant 100 ms → `read_state()` renvoie `None` → amorti puis fin (§8).
9. **Bornes** : manette à fond → `vx ≤ 0,3` dans les commandes envoyées (§9).
10. **Cadence** : 30 s en sim temps réel → période max et dépassements journalisés (§10).

*Relecture statique du code ; extraits non exécutés, à adapter. Non vérifié : valeurs kp/kd du modèle ONNX,
comportement du G1 quand le flux `rt/lowcmd` s'arrête.*
