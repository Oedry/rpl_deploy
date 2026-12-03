"""Simulation MuJoCo du G1-D : base, colonne, essais autonomes. Sans ONNX, torch ni ROS.

Le test poignets + pinces au Leap Motion n'est PAS ici : voir `deploy/g1d_mains`.
"""

import argparse
import json
import os
import queue
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def load_config(path):
    p = Path(path)
    p = p if p.is_file() else HERE / p
    if not p.is_file():
        p = HERE / "configs" / Path(path).name
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


import ctypes as C


class XInputGamepad(C.Structure):
    _fields_ = [
        ("buttons", C.c_uint16),
        ("lt", C.c_uint8),
        ("rt", C.c_uint8),
        ("lx", C.c_int16),
        ("ly", C.c_int16),
        ("rx", C.c_int16),
        ("ry", C.c_int16),
    ]


class XInputState(C.Structure):
    _fields_ = [("packet", C.c_uint32), ("gamepad", XInputGamepad)]


def signed_axis(raw):
    return raw / (32767.0 if raw >= 0 else 32768.0)


def decode_xinput(g, deadzone):
    from utils.math_tools import shape_axis

    b = g.buttons
    up = bool(b & (0x0200 | 0x0001))
    down = bool(b & (0x0100 | 0x0002))
    return (
        shape_axis(signed_axis(g.ly), deadzone),
        -shape_axis(signed_axis(g.rx), deadzone),
        int(up) - int(down),
        bool(b & 0x0010),
        bool(b & 0x1000),
    )


class NativeXbox:
    def __init__(self, cfg):
        self.cfg = cfg
        self.index = None
        self.raw = ""
        self.last_scan = -1e9
        for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                self.dll = C.WinDLL(name)
                self.get_state = self.dll.XInputGetState
                self.get_state.argtypes = [C.c_uint32, C.POINTER(XInputState)]
                self.get_state.restype = C.c_uint32
                break
            except (OSError, AttributeError):
                continue
        else:
            raise OSError("Aucune DLL XInput disponible")

    def read(self):
        state = XInputState()
        if self.index is None:
            now = time.monotonic()
            if now - self.last_scan < 0.5:
                return 0.0, 0.0, 0, False, True
            self.last_scan = now
            for i in range(4):
                if self.get_state(i, C.byref(state)) == 0:
                    self.index = i
                    print(f"[Xbox/XInput] Manette {i} connectee", flush=True)
                    break
        elif self.get_state(self.index, C.byref(state)) != 0:
            print("[Xbox/XInput] Manette deconnectee, freinage", flush=True)
            self.index = None
            self.raw = "deconnectee"
        if self.index is None:
            return 0.0, 0.0, 0, False, True
        g = state.gamepad
        self.raw = f"packet={state.packet} LY={g.ly} RX={g.rx} buttons=0x{g.buttons:04x}"
        return decode_xinput(g, self.cfg["deadzone"])

    def close(self):
        pass


class SDLXbox:
    def __init__(self, cfg):
        os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
        import pygame

        self.pg = pygame
        pygame.display.init()
        pygame.joystick.init()
        pygame.display.set_mode((320, 80))
        pygame.display.set_caption("Xbox input - G1-D")
        self.cfg = cfg
        self.pad = None
        self.raw = ""
        self.refresh()

    def refresh(self):
        for event in self.pg.event.get():
            if (
                event.type == self.pg.JOYDEVICEREMOVED
                and self.pad is not None
                and event.instance_id == self.pad.get_instance_id()
            ):
                self.pad.quit()
                self.pad = None
        if self.pad is not None and not self.pad.get_init():
            self.pad = None
        if self.pad is None and self.pg.joystick.get_count():
            self.pad = self.pg.joystick.Joystick(0)
            self.pad.init()
            print("[Xbox/SDL]", self.pad.get_name(), flush=True)

    def read(self):
        try:
            self.refresh()
            p = self.pad
            c = self.cfg
            if p is None:
                self.raw = "deconnectee"
                return 0.0, 0.0, 0, False, True
            from utils.math_tools import shape_axis

            axes = [p.get_axis(i) for i in range(p.get_numaxes())]
            buttons = [p.get_button(i) for i in range(p.get_numbuttons())]
            axis = lambda key: shape_axis(axes[c[key]], c["deadzone"]) if 0 <= c[key] < len(axes) else 0.0
            button = lambda key: 0 <= c[key] < len(buttons) and buttons[c[key]]
            hat = p.get_hat(0) if p.get_numhats() else (0, 0)
            h = int(bool(button("height_up_button"))) - int(bool(button("height_down_button")))
            if hat[1]:
                h = hat[1]
            self.raw = f"axes={[round(x, 2) for x in axes]} boutons={[i for i, x in enumerate(buttons) if x]} hat={hat}"
            return (
                -axis("forward_axis"),
                -axis("yaw_axis"),
                h,
                bool(button("quit_button")),
                bool(button("stop_button")),
            )
        except self.pg.error as e:
            self.raw = str(e)
            self.pad = None
            return 0.0, 0.0, 0, False, True

    def close(self):
        self.pg.quit()


class Xbox:
    def __init__(self, cfg, backend="auto"):
        if backend == "xinput" or (backend == "auto" and os.name == "nt"):
            try:
                self.impl = NativeXbox(cfg)
                print("[Xbox] Backend XInput natif", flush=True)
                return
            except OSError as e:
                if backend == "xinput":
                    raise
                print("[Xbox] XInput indisponible:", e, flush=True)
        self.impl = SDLXbox(cfg)
        print("[Xbox] Backend SDL", flush=True)

    @property
    def raw(self):
        return self.impl.raw

    def read(self):
        return self.impl.read()

    def close(self):
        self.impl.close()


def report_pad(pad, values):
    v, w, h, q, s = values
    print(
        f"[Xbox] {pad.raw} | avance={v:+.2f} rotation={w:+.2f} hauteur={h:+d} STOP={s} QUIT={q}", flush=True
    )


def test_pad(cfg, backend):
    pad = Xbox(cfg, backend)
    print("Tester sticks, LB/RB, A et Start. Ctrl+C pour quitter.", flush=True)
    try:
        while True:
            report_pad(pad, pad.read())
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        pad.close()


def report_lift(ctrl):
    d = ctrl.d
    fields = []
    for n in ctrl.lift:
        _, q, v, a = ctrl.idx[n]
        fields.append(
            f"{n}: q={d.qpos[q]:.4f} m cible={ctrl.goal[n]:.4f} m "
            f"rampe={ctrl.target[n]:.4f} m v={d.qvel[v]:+.4f} m/s "
            f"F={d.actuator_force[a]:+.1f} N biais={d.qfrc_bias[v]:+.1f} N "
            f"contrainte={d.qfrc_constraint[v]:+.1f} N I={ctrl.lift_i[n]:+.1f} N"
        )
    print(f"[Levage] t={d.time:.2f}s H_cible={ctrl.height:.3f} m | " + " | ".join(fields), flush=True)


def lift_test(m, d, ctrl, mj):
    dt = float(m.opt.timestep)

    def height():
        return sum(float(d.qpos[ctrl.idx[n][1]]) for n in ctrl.lift)

    def phase(label, seconds):
        print("[Test levage]", label, flush=True)
        n = max(1, round(seconds / dt))
        every = max(1, round(0.5 / dt))
        for k in range(n):
            mj.mj_step1(m, d)
            ctrl.apply(dt)
            mj.mj_step2(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise RuntimeError("Etat non fini")
            if (k + 1) % every == 0 or k == n - 1:
                report_lift(ctrl)

    def errors():
        return [float(d.qpos[ctrl.idx[n][1]] - ctrl.goal[n]) for n in ctrl.lift]

    phase("Stabilisation", 3.0)
    initial = height()
    initial_target = ctrl.height
    err0 = errors()
    delta = min(0.12, 0.42 - initial_target)
    if delta < 0.08:
        raise ValueError("height_initial trop elevee pour ce test: choisir 0.20 m")
    ctrl.height_command(delta)
    phase("Montee sans manette", 5.0)
    raised = height()
    err1 = errors()
    ctrl.height_command(-delta)
    phase("Descente sans manette", 5.0)
    lowered = height()
    err2 = errors()
    print(
        f"[Resultat] H_initial={initial:.4f} m H_haut={raised:.4f} m H_bas={lowered:.4f} m; "
        f"montee={raised - initial:+.4f} m descente={lowered - raised:+.4f} m",
        flush=True,
    )
    print(
        "[Resultat] Erreurs absolues par etage (mm), stabilisation/haut/bas:",
        np.round(1000 * np.array([err0, err1, err2]), 2).tolist(),
        flush=True,
    )
    if (
        max(abs(x) for x in err0 + err1 + err2) > 0.005
        or abs((raised - initial) - delta) > 0.01
        or abs((raised - lowered) - delta) > 0.01
    ):
        print(
            "[ECHEC] Suivi absolu ou course relative hors tolerance. Contacts finaux avec penetration > 1 mm:",
            flush=True,
        )
        for k in range(d.ncon):
            ct = d.contact[k]
            if ct.dist < -0.001:
                names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(g)) for g in ct.geom]
                print(f"  {names}: dist={ct.dist:.5f} m", flush=True)
        return 1
    print("[OK] Course a 10 mm pres et erreur de position par etage <= 5 mm aux trois paliers", flush=True)
    return 0


def drive_test(m, d, ctrl, mj):
    dt = float(m.opt.timestep)
    dec = int(ctrl.cfg["control_decimation"])
    floor = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "g1d_floor")
    wheels = {
        n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)
        for n in (
            "Left_Wheel_Link",
            "RIght_Wheel_Link",
            "Caster_FL_Wheel_Link",
            "Caster_FR_Wheel_Link",
            "Caster_RL_Wheel_Link",
            "Caster_RR_Wheel_Link",
        )
    }
    if floor < 0 or min(wheels.values()) < 0:
        raise ValueError("Utiliser la scene flat officielle pour --drive-test")
    phase_loads = []

    def report():
        loads = {n: 0.0 for n in wheels}
        for k in range(d.ncon):
            ct = d.contact[k]
            a, b = map(int, ct.geom)
            if floor not in (a, b):
                continue
            bid = int(m.geom_bodyid[b if a == floor else a])
            f = np.zeros(6)
            mj.mj_contactForce(m, d, k, f)
            for n, i in wheels.items():
                if bid == i:
                    loads[n] += float(f[0])
        print(
            f"[Drive] t={d.time:.2f} cmd={ctrl.cmd.round(3)} xy={d.xpos[ctrl.base][:2].round(4)} "
            f"roues_rad_s={[round(float(d.qvel[ctrl.idx[n][2]]), 3) for n in ctrl.wheels]} "
            f"couples_Nm={[round(float(d.actuator_force[ctrl.idx[n][3]]), 3) for n in ctrl.wheels]}",
            flush=True,
        )
        print("[Drive] charges normales N:", {n: round(x, 2) for n, x in loads.items()}, flush=True)
        phase_loads.append([loads["Left_Wheel_Link"], loads["RIght_Wheel_Link"]])

    def step(duration, v, w):
        for k in range(round(duration / dt)):
            if k % dec == 0:
                ctrl.base_command(v, w, dt * dec)
            mj.mj_step1(m, d)
            ctrl.apply(dt)
            mj.mj_step2(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise RuntimeError("Etat non fini")
            if (k + 1) % max(1, round(0.5 / dt)) == 0:
                report()
        mj.mj_kinematics(m, d)

    print("[Drive] Stabilisation, hauteur initiale", flush=True)
    step(3, 0, 0)
    pos = d.xpos[ctrl.base].copy()
    direction = d.xmat[ctrl.base].reshape(3, 3)[:, 0].copy()
    static_load = np.mean(phase_loads[-4:], axis=0)
    phase_loads.clear()
    print("[Drive] Avance a 0.25 m/s pendant 3 s", flush=True)
    step(3, 0.25, 0)
    forward_load = np.mean(phase_loads, axis=0)
    phase_loads.clear()
    dx = float((d.xpos[ctrl.base] - pos) @ direction)
    step(1, 0, 0)
    R0 = d.xmat[ctrl.base].reshape(3, 3).copy()
    print("[Drive] Rotation a 0.4 rad/s pendant 2 s", flush=True)
    step(2, 0, 0.4)
    R = R0.T @ d.xmat[ctrl.base].reshape(3, 3)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    print(f"[Drive resultat] avance={dx:.4f} m rotation={yaw:+.4f} rad", flush=True)
    print(
        "[Drive resultat] charges moyennes G/D au repos (N):",
        static_load.round(2).tolist(),
        "en avance:",
        forward_load.round(2).tolist(),
        flush=True,
    )
    if min(static_load) < 10 or min(forward_load) < 10:
        print("[ECHEC] Charge motrice insuffisante (seuil diagnostic: 10 N par roue)", flush=True)
        return 1
    if dx < 0.10 or abs(yaw) < 0.15:
        print("[ECHEC] Deplacement ou rotation insuffisants", flush=True)
        return 1
    if yaw < 0:
        print("[ECHEC] Rotation dans le mauvais sens", flush=True)
        return 1
    print("[OK] Translation et rotation detectees; pas une validation complete de la traction", flush=True)
    return 0


def interactive_command(ctrl, cfg, values, dt, use_base=True):
    v, w, h, quit_, stop = values
    if quit_:
        return False
    ctrl.base_command(
        v * cfg["max_forward"] if use_base and not stop else 0.0,
        w * cfg["max_yaw"] if use_base and not stop else 0.0,
        dt,
        immediate=stop or not use_base,
    )
    ctrl.height_command(h * cfg["height_speed"] * dt)
    return True


def scripted_input(t, cfg):
    if t < 3:
        return (0.0, 0.0, 0, False, True)
    if t < 6:
        return (0.25 / cfg["max_forward"], 0.0, 0, False, False)
    if t < 7:
        return (0.0, 0.0, 0, False, True)
    if t < 9:
        return (0.0, 0.4 / cfg["max_yaw"], 0, False, False)
    if t < 12:
        return (0.0, 0.0, 1, False, True)
    if t < 15:
        return (0.0, 0.0, -1, False, True)
    if t < 17:
        return (0.0, 0.0, 0, False, True)
    return (0.0, 0.0, 0, True, True)


def collision_report(m, d, mj):
    groups = {"sol": {}, "obstacle": {}, "auto": {}}
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(g)) or f"geom_{g}" for g in c.geom]
        robot = [n.startswith("g1d_") and n not in ("g1d_floor", "g1d_test_wall") for n in names]
        if not any(robot):
            continue
        force = np.zeros(6)
        mj.mj_contactForce(m, d, i, force)
        if force[0] <= 0:
            continue
        kind = (
            "auto"
            if all(robot)
            else ("sol" if any(n == "g1d_floor" or n.startswith("Sol_c") for n in names) else "obstacle")
        )
        key = " / ".join(sorted(names))
        groups[kind][key] = groups[kind].get(key, 0.0) + float(force[0])
    disabled = bool(m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_CONTACT))
    print(f"[Contacts] t={d.time:.2f} ncon={d.ncon} contact_desactive={disabled}", flush=True)
    for kind, forces in groups.items():
        print(f"  {kind}: {len(forces)} paires, somme Fnorm={sum(forces.values()):.1f} N", flush=True)
        for name, f in sorted(forces.items(), key=lambda x: -x[1])[:5]:
            print(f"    {name}: {f:.1f} N", flush=True)


def collision_test(m, d, ctrl, mj):
    dt = float(m.opt.timestep)
    wall = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "g1d_test_wall")
    if wall < 0:
        raise RuntimeError("Mur de test absent")
    peak = 0.0
    active_steps = 0
    max_x = -1e9
    for k in range(round(12 / dt)):
        t = k * dt
        ctrl.base_command(0.25 if 3 <= t < 11 else 0.0, 0.0, dt)
        mj.mj_step1(m, d)
        ctrl.apply(dt)
        mj.mj_step2(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("Etat non fini")
        fsum = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0 or wall not in c.geom:
                continue
            other = int(c.geom[0] if c.geom[1] == wall else c.geom[1])
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, other) or ""
            if not name.startswith("g1d_") or name == "g1d_floor":
                continue
            force = np.zeros(6)
            mj.mj_contactForce(m, d, i, force)
            fsum += max(0.0, float(force[0]))
        peak = max(peak, fsum)
        active_steps += int(fsum > 1.0)
        mj.mj_kinematics(m, d)
        max_x = max(max_x, float(d.xpos[ctrl.base, 0]))
        if (k + 1) % max(1, round(0.5 / dt)) == 0:
            print(f"[Mur] t={d.time:.2f} x={d.xpos[ctrl.base, 0]:.4f} m Fnorm={fsum:.1f} N", flush=True)
    print(
        f"[Mur resultat] Fmax={peak:.2f} N duree_contact={active_steps * dt:.3f} s x_max={max_x:.4f} m",
        flush=True,
    )
    ok = peak > 5 and active_steps * dt > 0.1 and 0.1 < max_x < 0.87
    print(
        "[OK] Contact avec mur et chassis non traversant" if ok else "[ECHEC] Contact ou arret non confirme",
        flush=True,
    )
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description="Unitree G1-D + Dex1-1 / Dex2/5 (MuJoCo)")
    p.add_argument(
        "--robot", choices=["g1d", "original"], default="g1d", help="Choix du robot via run_sim.py"
    )
    p.add_argument("config_file", nargs="?", default=None)
    p.add_argument("--only", choices=["hands", "locomotion", "all"], default="locomotion")
    p.add_argument("--scene-xml", default=None, help="MJCF à charger à la place de la scène choisie")
    p.add_argument("--hauteur-initiale", type=float, default=0.05, help="hauteur de colonne au départ (m)")
    p.add_argument("--spawn-xy", default=None, help="position x,y de départ de la base (m)")
    p.add_argument(
        "--hand", choices=["dex1", "dex2_5"], default="dex1", help="dex1: deux mors; dex2_5: cinq doigts"
    )
    p.add_argument("--scene", choices=["metro", "flat"], default=None)
    p.add_argument("--headless", action="store_true", help="Test physique sans affichage ni capteur/manette")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument(
        "--no-pad",
        action="store_true",
        help="Laisse la base immobile; commandes clavier de hauteur disponibles",
    )
    p.add_argument("--pad-backend", choices=["auto", "xinput", "sdl"], default="auto")
    p.add_argument("--pad-test", action="store_true", help="Test manette sans MuJoCo")
    p.add_argument(
        "--live-pad", action="store_true", help="Pilotage Xbox sans viewer, avec mesures physiques"
    )
    p.add_argument("--viewer-test", action="store_true", help="Cycle automatique avec viewer, sans Xbox")
    p.add_argument("--pad-debug", action="store_true", help="Affiche les commandes et etat physique")
    p.add_argument(
        "--official-contacts",
        action="store_true",
        help="Geometries de collision originales, sans correction de traction",
    )
    p.add_argument(
        "--drive-test", action="store_true", help="Test autonome de translation, rotation et charge des roues"
    )
    p.add_argument(
        "--lift-test", action="store_true", help="Essai autonome de montee/descente sans manette ni viewer"
    )
    p.add_argument(
        "--show-collisions",
        action="store_true",
        help="Affiche les volumes et forces de contact (C pour basculer)",
    )
    p.add_argument(
        "--collision-debug", action="store_true", help="Journal des forces sol/obstacles/auto-collisions"
    )
    p.add_argument(
        "--collision-test", action="store_true", help="Test autonome contre un mur fixe, Dex1 sur sol plat"
    )
    args = p.parse_args()
    if args.only != "locomotion":
        p.error(
            "le test poignets + pinces au Leap Motion est dans deploy/g1d_mains : "
            "cd deploy && python -m g1d_mains --mode sim"
        )
    if args.config_file is None:
        dex1_cfg = HERE / "configs/g1d_dex1_1.yaml"
        args.config_file = (
            "configs/g1d_dex1_1.yaml"
            if (args.hand == "dex1" and dex1_cfg.is_file())
            else "configs/g1d_dex2_5.yaml"
        )
    cfg = load_config(args.config_file)
    scene = args.scene or ("flat" if (args.lift_test or args.drive_test) else cfg["scene"])
    if args.collision_test:
        if (
            args.hand != "dex1"
            or args.official_contacts
            or args.scene == "metro"
            or any((
                args.lift_test,
                args.drive_test,
                args.headless,
                args.live_pad,
                args.viewer_test,
                args.pad_test,
            ))
        ):
            p.error("--collision-test: Dex1, sol plat corrige, seul mode de test")
        scene = "flat"
    if args.live_pad or args.viewer_test:
        if args.headless or args.lift_test or args.drive_test or args.pad_test:
            p.error("Choisir un seul mode de test")
        if args.live_pad and (args.no_pad or args.viewer_test):
            p.error("--live-pad requiert une manette, sans --viewer-test")
        args.only = "locomotion"
        args.pad_debug = True
        scene = args.scene or "flat"
    print(f"[G1-D V8] Lanceur interactif: {Path(__file__).resolve()} | mode={args.only}", flush=True)
    if args.pad_test:
        return test_pad(cfg["pad"], args.pad_backend)
    import mujoco as mj

    from controllers.g1d import G1DController

    variant = "g1d_dex1_1" if args.hand == "dex1" else "g1d_dex2_5"
    stem = "rico_scene_" + variant if scene == "metro" else variant
    xml = HERE / "scene" / (stem + ("" if args.official_contacts else "_traction") + ".xml")
    if args.hand == "dex1":
        xml = xml.with_name(xml.stem + "_contacts.xml")
    if args.collision_test:
        xml = HERE / "scene/g1d_dex1_collision_test.xml"
        if args.scene_xml:
            p.error("--scene-xml est incompatible avec --collision-test")
    if args.scene_xml:
        xml = Path(args.scene_xml)
        xml = xml if xml.is_absolute() else HERE / xml
    print(f"[G1-D] Modele: {xml.name} (collision de roulement corrigee si suffixe _traction)", flush=True)
    m = mj.MjModel.from_xml_path(str(xml))
    m.opt.timestep = float(cfg["simulation_dt"])
    d = mj.MjData(m)
    manifest = json.loads(
        (
            HERE / "scene" / ("g1d_dex1_1_manifest.json" if args.hand == "dex1" else "g1d_manifest.json")
        ).read_text()
    )
    ctrl = G1DController(m, d, manifest, cfg)

    if not (args.lift_test or args.drive_test or args.collision_test or args.viewer_test):
        init_h = float(args.hauteur_initiale)
        if hasattr(ctrl, "height") and hasattr(ctrl, "height_command"):
            ctrl.height_command(init_h - float(ctrl.height))

    if args.spawn_xy:
        xy = [float(x) for x in args.spawn_xy.split(",")]
        root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "floating_base_joint")
        q = m.jnt_qposadr[root]
        d.qpos[q : q + 2] = xy
        mj.mj_forward(m, d)
    dt = m.opt.timestep
    dec = int(cfg["control_decimation"])
    assert dt > 0 and dec > 0
    if m.opt.integrator not in (mj.mjtIntegrator.mjINT_IMPLICIT, mj.mjtIntegrator.mjINT_IMPLICITFAST):
        raise ValueError("Lift V5 requiert implicit ou implicitfast")
    if args.collision_test:
        raise SystemExit(collision_test(m, d, ctrl, mj))
    if args.lift_test:
        raise SystemExit(lift_test(m, d, ctrl, mj))
    if args.drive_test:
        raise SystemExit(drive_test(m, d, ctrl, mj))
    if args.headless:
        for k in range(int(args.seconds / dt)):
            mj.mj_step1(m, d)
            ctrl.apply(dt)
            mj.mj_step2(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise RuntimeError("Etat non fini")
        print(f"[G1-D] headless: t={d.time:.3f}s nq={m.nq} nv={m.nv} nu={m.nu} base={d.xpos[ctrl.base]}")
        return
    if not args.live_pad:
        import mujoco.viewer
    use_base = True
    pad = None
    keys = queue.SimpleQueue()
    keyboard = (0.0, 0.0)
    keyboard_active = False
    try:
        if not args.no_pad and not args.viewer_test:
            pad = Xbox(cfg["pad"], args.pad_backend)
        print(
            f"[G1-D V8] {args.only}, scene={xml.name}, dt={dt}, dec={dec}, viewer={not args.live_pad}",
            flush=True,
        )
        if args.viewer_test:
            print(
                "[Viewer test] Cycle automatique: repos, avance, rotation, montee, descente; 17 s simulees.",
                flush=True,
            )
        context = (
            nullcontext(None) if args.live_pad else mujoco.viewer.launch_passive(m, d, key_callback=keys.put)
        )
        with context as viewer:
            if viewer is not None:
                with viewer.lock():
                    viewer.cam.lookat[:] = d.xpos[ctrl.base] + [0, 0, 0.7]
                    viewer.cam.distance = 2.6
                    viewer.cam.azimuth = 145
                    viewer.cam.elevation = -15
                    viewer.opt.geomgroup[3] = int(args.show_collisions)
                    viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = int(args.show_collisions)
                    viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = int(args.show_collisions)
            last_debug = -1e9
            debug_sim = 0.0
            last_values = None
            last_contact = -1e9
            origin = d.xpos[ctrl.base][:2].copy()
            while viewer is None or viewer.is_running():
                start = time.monotonic()
                values = (
                    scripted_input(d.time, cfg)
                    if args.viewer_test
                    else (pad.read() if pad else (0.0, 0.0, 0, False, True))
                )
                v, w, h, quit_, stop = values
                if quit_:
                    break
                with viewer.lock() if viewer is not None else nullcontext():
                    while not keys.empty():
                        key = keys.get()
                        if args.viewer_test:
                            continue
                        if key in (ord("C"), ord("c")) and viewer is not None:
                            args.show_collisions = not args.show_collisions
                            viewer.opt.geomgroup[3] = int(args.show_collisions)
                            viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = int(args.show_collisions)
                            viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = int(args.show_collisions)
                        elif key in (265, ord("U"), ord("u")):
                            ctrl.height_command(0.02)
                        elif key in (264, ord("J"), ord("j")):
                            ctrl.height_command(-0.02)
                        elif key in (ord("8"), ord("2"), ord("4"), ord("6"), 32, ord("0")):
                            keyboard = {
                                ord("8"): (0.6, 0.0),
                                ord("2"): (-0.6, 0.0),
                                ord("4"): (0.0, 0.6),
                                ord("6"): (0.0, -0.6),
                            }.get(key, (0.0, 0.0))
                            keyboard_active = key != ord("0")
                            print(f"[Clavier] actif={keyboard_active} consigne={keyboard}", flush=True)
                        elif key in (ord("G"), ord("g"), ord("H"), ord("h")) and ctrl.gripper:
                            for side in ("left", "right"):
                                ctrl.gripper_command(side, 1.0 if key in (ord("G"), ord("g")) else 0.0)
                    if keyboard_active:
                        if pad and stop:
                            keyboard = (0.0, 0.0)
                        v, w = keyboard
                        stop = (v == 0.0 and w == 0.0) or (pad is not None and stop)
                    effective = (v, w, h, quit_, stop)
                    interactive_command(ctrl, cfg, effective, dt * dec, use_base)
                    previous = d.xpos[ctrl.base].copy()
                    for _ in range(dec):
                        mj.mj_step1(m, d)
                        ctrl.apply(dt)
                        mj.mj_step2(m, d)
                    mj.mj_kinematics(m, d)
                    if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                        raise RuntimeError("Etat non fini")
                    if viewer is not None:
                        viewer.cam.lookat[:2] += d.xpos[ctrl.base][:2] - previous[:2]
                    now = time.monotonic()
                    if args.collision_debug and now - last_contact >= 0.5:
                        last_contact = now
                        collision_report(m, d, mj)
                    signature = (round(v, 1), round(w, 1), h, stop, keyboard_active)
                    if args.pad_debug and (now - last_debug >= 0.5 or signature != last_values):
                        ratio = (d.time - debug_sim) / (now - last_debug) if last_debug >= 0 else 0.0
                        last_debug = now
                        debug_sim = d.time
                        last_values = signature
                        if pad:
                            report_pad(pad, values)
                        print(
                            f"[V6] t={d.time:.3f} RTF={ratio:.2f} source={'script' if args.viewer_test else 'clavier' if keyboard_active else 'Xbox' if pad else 'aucune'} "
                            f"input=({v:+.2f},{w:+.2f},{h:+d}) STOP={stop} cmd={ctrl.cmd.round(3)} H_cible={ctrl.height:.4f} "
                            f"H_reelle={sum(float(d.qpos[ctrl.idx[n][1]]) for n in ctrl.lift):.4f} "
                            f"xy={d.xpos[ctrl.base][:2].round(4)} delta_xy={(d.xpos[ctrl.base][:2] - origin).round(4)} "
                            f"roues={[round(float(d.qvel[ctrl.idx[n][2]]), 3) for n in ctrl.wheels]}",
                            flush=True,
                        )
                if viewer is not None:
                    viewer.sync()
                time.sleep(max(0, dt * dec - (time.monotonic() - start)))
    except KeyboardInterrupt:
        print("[G1-D V8] Arret utilisateur", flush=True)
    finally:
        if pad:
            pad.close()


if __name__ == "__main__":
    main()
