"""--observe : lecture seule STRICTE du lowstate (calibration C1).

N'importe PAS garde_bas_niveau, ne crée AUCUN ChannelPublisher, n'appelle ni
ReleaseMode ni SelectMode ni aucune écriture. Ne touche à aucun handler de signal.
Fait seulement : ChannelFactoryInitialize + ChannelSubscriber("rt/lowstate"),
CheckMode() en lecture (try/except), puis affiche l'état 1 fois/s pendant 10 s.
"""
import json
import os
import struct
import time

import numpy as np

LOWSTATE_TOPIC = "rt/lowstate"


def run_observe(iface: str = "", duree: float = 10.0, log_dir: str = "") -> int:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    if iface:
        ChannelFactoryInitialize(0, iface)
    else:
        ChannelFactoryInitialize(0)

    # CheckMode en lecture seule (résultat affiché, jamais de Release/Select)
    try:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        msc = MotionSwitcherClient()
        msc.SetTimeout(3.0)
        msc.Init()
        code, data = msc.CheckMode()
        print(f"[OBSERVE] CheckMode -> code={code} data={data}", flush=True)
    except Exception as e:
        print(f"[OBSERVE] CheckMode indisponible (lecture seule, ignoré) : {e}", flush=True)

    # default_angles via le même code que le runtime (métadonnées ONNX), sans lancer de politique
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from policy_fastsac import BODY_JOINT_NAMES, DEFAULT29
    default_angles = np.asarray(DEFAULT29, dtype=np.float64)

    last = {"msg": None}

    def _on_lowstate(msg):
        last["msg"] = msg

    sub = ChannelSubscriber(LOWSTATE_TOPIC, LowState_)
    sub.Init(_on_lowstate, 10)

    t0 = time.monotonic()
    while time.monotonic() - t0 < duree:
        time.sleep(1.0)
        msg = last["msg"]
        if msg is None:
            print("[OBSERVE] aucun rt/lowstate reçu", flush=True)
            continue
        q = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float64)
        d = np.abs(q - default_angles)
        i_max = int(np.argmax(d))
        w, x, y, z = (float(v) for v in msg.imu_state.quaternion)
        incl = float(np.arccos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        gyro = np.asarray(msg.imu_state.gyroscope, dtype=np.float64)
        keys = struct.unpack_from("<H", bytes(msg.wireless_remote), 2)[0]
        print(f"[OBSERVE] t={time.monotonic()-t0:.1f}s tick={msg.tick} mode_machine={msg.mode_machine} "
              f"d={d.max():.3f} rad (joint {BODY_JOINT_NAMES[i_max]}) incl={incl:.3f} rad "
              f"gyro={np.linalg.norm(gyro):.3f} rad/s remote=0x{keys:04x}", flush=True)

    # tableau final trié par écart décroissant + sauvegarde JSON
    msg = last["msg"]
    rows = []
    if msg is not None:
        q = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float64)
        for i in np.argsort(-np.abs(q - default_angles)):
            rows.append({"joint": BODY_JOINT_NAMES[i], "q": float(q[i]),
                         "default": float(default_angles[i]),
                         "ecart": float(abs(q[i] - default_angles[i]))})
    out = {"t": time.time(), "joints": rows}
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"observe_{int(time.time())}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[OBSERVE] tableau sauvegardé : {path}", flush=True)
    for r in rows[:10]:
        print(f"  {r['joint']:28s} q={r['q']:+.3f} def={r['default']:+.3f} ecart={r['ecart']:.3f}",
              flush=True)
    sub.Close()
    return 0
