# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4 — deploy/deploy_real/adapter_dds.py. inchangé (imports unitree_sdk2py en local, --robot uniquement).
# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/adapter_dds.py).
# Adapter DDS réel (unitree_sdk2_python) pour le G1 EDU 29dof (SDK2 lowlevel, PC
# 192.168.123.99/24). RÈGLE ABSOLUE 4 : aucune connexion réseau sans le flag --robot :
#   - DDSStubBackend est injecté par défaut et lève une erreur explicite à tout usage ;
#   - DDSBackend (vrai) n'est construit que si --robot est passé explicitement.
# Toutes les valeurs SDK (topics, types unitree_hg, Mode.PR, mode moteur=1, CRC,
# mode_machine recopié) viennent de l'exemple officiel g1_low_level_example.py du repo
# unitree_sdk2_python — cf. mapping.md. Aucune valeur inventée.
import struct
import time

import numpy as np

from backend import Backend, G1_NUM_MOTOR

# Constantes sourcées (exemple officiel unitree_sdk2_python example/g1/low_level/
# g1_low_level_example.py + configs/g1.yaml du repo) :
LOWCMD_TOPIC = "rt/lowcmd"       # g1_low_level_example.py / configs/g1.yaml
LOWSTATE_TOPIC = "rt/lowstate"   # idem
MODE_PR = 0                      # Mode.PR = 0 (Series Control Pitch/Roll)
MOTOR_MODE_ENABLE = 1            # motor_cmd[i].mode = 1 -> Enable
LOWSTATE_TIMEOUT = 0.05          # §8 : s sans lowstate frais -> read_state() renvoie None
# §14 : vitesse_cible_max du garde. Le document mentor propose None (désactive la limite
# de variation de consigne, utile pour une politique RL) mais précise « accord mentor
# requis » : on garde la valeur par défaut 3.0 rad/s. None UNIQUEMENT sur ordre écrit.
GARDE_VITESSE_CIBLE_MAX = 3.0


class DDSStubBackend(Backend):
    """Stub sans réseau : toute tentative lève une erreur explicite (mode SÉCURITÉ)."""

    name = "dds-stub"

    def _refuse(self):
        raise RuntimeError(
            "[DDS] connexion réelle REFUSÉE : relancer avec le flag explicite --robot "
            "(aucune tentative réseau par défaut, règle absolue 4)."
        )

    def read_state(self):
        self._refuse()

    def write_cmd(self, cmd):
        self._refuse()

    def advance(self, dt):
        self._refuse()


class DDSBackend(Backend):
    """Backend DDS réel — construit UNIQUEMENT avec --robot (jamais en sim/mock).

    Imports unitree_sdk2py faits ici, en local : runtime.py et teleop.py restent
    sans aucun import SDK (règle absolue 2).
    """

    name = "dds"

    def __init__(self, network_interface: str = ""):
        # §14 : tout dans le thread principal (garde.demarrer() pose des signal.signal).
        # Import PARESSEUX du garde : sim et tests fonctionnent sans SDK ni garde.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # local, --robot only
        from garde_bas_niveau import Garde

        if network_interface:
            ChannelFactoryInitialize(0, network_interface)   # ex. interface vers 192.168.123.99/24
        else:
            ChannelFactoryInitialize(0)
        self._release_unitree_mode()   # §5 : AVANT le garde (CheckMode/ReleaseMode)
        # §14 : SEUL le garde publie sur rt/lowcmd — ce backend ne crée AUCUN publisher.
        self.garde = Garde("g1", vitesse_cible_max=GARDE_VITESSE_CIBLE_MAX)
        self.garde.demarrer()
        self._cmd = self.garde.nouvelle_commande()   # créée UNE fois, réutilisée (envoyer copie)
        self._last_tick = None       # §8 : fraîcheur suivie via le champ tick du lowstate
        self._t_tick = -1.0
        self._next = None            # §10 : prochaine échéance (cadence sur deadline)
        self._overruns = 0           # §10 : nombre de dépassements d'échéance
        self._period_max = 0.0       # §10 : période max constatée (s)
        self._last_adv = None
        print(f"[DDS] backend réel initialisé via le garde : topic {LOWCMD_TOPIC} (garde), "
              f"lecture {LOWSTATE_TOPIC} via garde.etat(), vitesse_cible_max="
              f"{self.garde.vitesse_cible_max}", flush=True)

    def _release_unitree_mode(self):
        """§5 : relâche le contrôleur Unitree actif (sinon deux contrôleurs sur les mêmes
        moteurs). API vérifiée dans unitree_sdk2py/comm/motion_switcher/motion_switcher_client.py :
        CheckMode() -> (code, dict|None) avec result["name"], ReleaseMode(), SetTimeout().
        ReleaseMode sur un robot debout le fait s'affaisser : uniquement au palan ou en mode debug."""
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        for _ in range(10):
            status, result = msc.CheckMode()
            if status == 0 and not (result or {}).get("name"):
                break
            msc.ReleaseMode()
            time.sleep(1.0)
        else:
            raise RuntimeError("[DDS] mode Unitree toujours actif après ReleaseMode : refus de démarrer")

    def is_active(self) -> bool:
        """§14 : le backend est actif tant que le garde l'est."""
        return self.garde.actif()

    def read_state(self):
        # §14 : état via garde.etat() (API publique uniquement). §8 : fraîcheur suivie
        # par le changement du champ tick du lowstate (timeout 0,05 s).
        if not self.garde.actif():
            return None
        s = self.garde.etat()
        if s is None:
            return None
        tick = int(getattr(s, "tick", 0))
        now = time.monotonic()
        if tick != self._last_tick:
            self._last_tick = tick
            self._t_tick = now
        if now - self._t_tick > LOWSTATE_TIMEOUT:
            return None  # lowstate figé/périmé -> watchdog du runtime (amorti puis stop)
        return {
            "t": time.monotonic(),   # §3 : horloge monotone locale, le runtime rend relatif
            "base_pos": np.zeros(3),  # non exposé par LowState_ hg (pas de base odom) -> neutre
            "has_base_pos": False,    # §7 : z non mesuré en réel, chute détectée par inclinaison/gyro
            "base_quat": np.asarray(s.imu_state.quaternion, dtype=np.float64),  # w,x,y,z
            "base_lin_vel": np.zeros(3),
            "base_ang_vel": np.asarray(s.imu_state.gyroscope, dtype=np.float64),  # gyro corps
            "imu_quaternion": np.asarray(s.imu_state.quaternion, dtype=np.float64),
            "imu_gyroscope": np.asarray(s.imu_state.gyroscope, dtype=np.float64),
            "imu_accelerometer": np.asarray(s.imu_state.accelerometer, dtype=np.float64),
            # §6 : décodage L2+B identique au garde (octets 2-3 de wireless_remote)
            "remote_keys": struct.unpack_from("<H", bytes(s.wireless_remote), 2)[0],
            "joint_q": np.array([s.motor_state[i].q for i in range(G1_NUM_MOTOR)], dtype=np.float64),
            "joint_dq": np.array([s.motor_state[i].dq for i in range(G1_NUM_MOTOR)], dtype=np.float64),
            "mode_machine": int(s.mode_machine),  # recopié dans chaque cmd (exemple SDK)
        }

    def write_cmd(self, cmd: dict) -> None:
        # §14 : on remplit la commande du garde (CRC, mode_machine, bornes : faits par
        # le garde) et on la lui confie ; envoyer() en prend une copie.
        c = self._cmd
        c.mode_pr = int(cmd.get("mode_pr", MODE_PR))            # Mode.PR = 0 (exemple SDK)
        for i in range(G1_NUM_MOTOR):
            m = c.motor_cmd[i]
            m.mode = MOTOR_MODE_ENABLE                          # 1 = Enable
            m.q = float(cmd["q"][i])
            m.dq = float(cmd["dq"][i])
            m.tau = float(cmd["tau"][i])
            m.kp = float(cmd["kp"][i])
            m.kd = float(cmd["kd"][i])
        self.garde.envoyer(c)

    def advance(self, dt: float) -> None:
        # §10 : cadence sur échéance (et non sleep(dt) après le calcul)
        now = time.monotonic()
        if self._last_adv is not None:
            self._period_max = max(self._period_max, now - self._last_adv)
        self._last_adv = now
        if self._next is None:
            self._next = now
        retard = self._next - now
        if retard > 0:
            time.sleep(retard)
        else:
            self._overruns += 1          # à journaliser ; si fréquent : problème
            self._next = time.monotonic()
        self._next += float(dt)

    def close(self) -> None:
        # §14 : laisse le garde faire son amorti (1 s) puis arrêt + bilan
        self.garde.fermer()
