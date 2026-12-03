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
import threading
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
        from unitree_sdk2py.core.channel import (  # noqa: local import, --robot only
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import (
            unitree_hg_msg_dds__LowCmd_,
            unitree_hg_msg_dds__LowState_,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        if network_interface:
            ChannelFactoryInitialize(0, network_interface)   # ex. interface vers 192.168.123.99/24
        else:
            ChannelFactoryInitialize(0)
        self._release_unitree_mode()   # §5 : AVANT tout publisher sur rt/lowcmd
        self._LowCmd_ = LowCmd_
        self._LowState_ = LowState_
        self._pub = ChannelPublisher(LOWCMD_TOPIC, LowCmd_)
        self._pub.Init()
        self._lowstate = None
        self._lowstate_t = -1.0
        self._lock = threading.Lock()   # §8 : le callback DDS tourne dans un autre thread
        self._sub = ChannelSubscriber(LOWSTATE_TOPIC, LowState_)
        self._sub.Init(self._on_lowstate, 10)
        self._crc = CRC()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._next = None            # §10 : prochaine échéance (cadence sur deadline)
        self._overruns = 0           # §10 : nombre de dépassements d'échéance
        self._period_max = 0.0       # §10 : période max constatée (s)
        self._last_adv = None
        print(f"[DDS] backend réel initialisé : topics {LOWCMD_TOPIC}/{LOWSTATE_TOPIC}, "
              f"type unitree_hg (robot 192.168.123.99/24)", flush=True)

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

    def _on_lowstate(self, msg) -> None:
        with self._lock:               # §8 : horodatage monotonic + verrou (thread DDS)
            self._lowstate = msg
            self._lowstate_t = time.monotonic()

    def read_state(self):
        with self._lock:
            s = self._lowstate
            fresh = s is not None and (time.monotonic() - self._lowstate_t) <= LOWSTATE_TIMEOUT
        if not fresh:
            return None  # §8 : lowstate perdu/périmé -> watchdog du runtime (amorti puis stop)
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
        c = self._cmd
        c.mode_pr = int(cmd.get("mode_pr", MODE_PR))            # Mode.PR = 0 (exemple SDK)
        c.mode_machine = int(cmd.get("mode_machine", 0))         # recopié du lowstate
        for i in range(G1_NUM_MOTOR):
            m = c.motor_cmd[i]
            m.mode = int(cmd["mode"][i]) if "mode" in cmd else MOTOR_MODE_ENABLE  # 1=Enable
            m.q = float(cmd["q"][i])
            m.dq = float(cmd["dq"][i])
            m.tau = float(cmd["tau"][i])
            m.kp = float(cmd["kp"][i])
            m.kd = float(cmd["kd"][i])
        c.crc = self._crc.Crc(c)   # CRC obligatoire avant Write (exemple SDK g1_low_level)
        self._pub.Write(c)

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
        pass
