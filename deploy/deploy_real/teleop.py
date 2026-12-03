# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/teleop.py).
# RÈGLE ABSOLUE 2 : AUCUN import mujoco ni unitree_sdk2 dans ce fichier.
# Deux modes :
#   - manette RÉELLE détectée (pygame/SDL) : le périphérique est IDENTIFIÉ (chemin
#     /dev/input/jsX + nom lu dans /sys), jamais supposé d'un modèle particulier ;
#   - mode pad scripté (headless) : séquence de phases (durée, consigne, live).
# L'API est read(now) -> (cmd (vx,vy,wz) bruts, t_last_update) dans la base de temps
# du backend ; le watchdog du runtime (silence > 0.1 s) s'applique sur t_last_update.
import os
import time

import numpy as np

# Conventions axes/boutons SDL génériques (identiques au harness repo controllers/
# locomotion.py) — le NOM du pad est lu sur le périphérique, pas supposé.
AX_LX, AX_LY, AX_RX, AX_L2 = 0, 1, 3, 2
BTN_STOP = 0          # arrêt doux -> consignes zéro (convention harness repo)
DEADZONE = 0.15       # idem harness repo (controllers/locomotion.py)

# Plages des sticks -> consignes (le runtime clamp ensuite : vx∈[0,0.5], vy∈±0.4, wz∈±0.8)
STICK_VX = 0.5
STICK_VY = 0.4
STICK_WZ = 0.8


def _shape_axis(v: float, deadzone: float = DEADZONE) -> float:
    v = float(np.clip(v, -1.0, 1.0))
    if abs(v) < deadzone:
        return 0.0
    return (v - np.sign(v) * deadzone) / (1.0 - deadzone)


def detect_gamepads() -> list[dict]:
    """Détection des périphériques /dev/input/js* : chemins + nom sysfs.

    Ne suppose aucun modèle : retourne ce que le système rapporte, ou [] si aucun.
    """
    pads = []
    for js in sorted(os.listdir("/dev/input")) if os.path.isdir("/dev/input") else []:
        if not js.startswith("js"):
            continue
        path = f"/dev/input/{js}"
        name = ""
        sysname = f"/sys/class/input/{js}/device/name"
        if os.path.exists(sysname):
            with open(sysname) as f:
                name = f.read().strip()
        pads.append({"path": path, "name": name or "(nom inconnu)"})
    return pads


# Noms à rejeter : souris/clavier exposés aussi en js* (ex. js0 = souris ILIT2901).
_REJECT = ("mouse", "keyboard", "touchpad", "trackpoint")


def is_gamepad(name: str) -> bool:
    n = name.lower()
    return not any(r in n for r in _REJECT)


def pick_gamepad() -> dict | None:
    """Premier périphérique js* VRAIMENT manette (souris/clavier refusés par nom)."""
    for p in detect_gamepads():
        if is_gamepad(p["name"]):
            return p
    return None


class RealPadTeleop:
    """Manette réelle via pygame. L-pad identifiée à l'init et journalisée.

    read(now) -> (cmd brut, t_last_update). Si le pad est débranché/perdu, t_last_update
    n'est plus rafraîchi -> watchdog runtime (silence > 0.1 s -> consignes zéro).
    """

    def __init__(self, index: int = 0):
        import pygame  # import local : pygame n'est pas un backend robot
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        self._pygame = pygame
        pygame.init()
        pygame.joystick.init()
        dev = pick_gamepad()
        if pygame.joystick.get_count() == 0 or dev is None:
            raise RuntimeError(f"aucune manette détectée (pygame={pygame.joystick.get_count()}, "
                               f"js* filtrés={detect_gamepads()})")
        self.device = dev  # {'path': /dev/input/jsX, 'name': ...} — souris/clavier refusés
        self.pad = pygame.joystick.Joystick(index)
        self.pad.init()
        self.name = self.pad.get_name()
        self.guid = self.pad.get_guid()
        self.n_axes = self.pad.get_numaxes()
        self.n_buttons = self.pad.get_numbuttons()
        print(f"[TELEOP] manette RÉELLE identifiée : '{self.name}' | {dev['path']} "
              f"'{dev['name']}' | GUID {self.guid} | {self.n_axes} axes, {self.n_buttons} boutons, "
              f"{self.pad.get_numhats()} hat(s) — modèle non supposé", flush=True)

    def read(self, now: float):
        pg = self._pygame
        try:
            pg.event.pump()
            if pg.joystick.get_count() == 0:
                # manette DÉBRANCHÉE : timestamp périmé -> watchdog runtime (silence > 0.1 s)
                return (0.0, 0.0, 0.0), now - 1.0
            if self.pad.get_numaxes() > AX_LY:
                ly = self.pad.get_axis(AX_LY)
                lx = self.pad.get_axis(AX_LX) if self.pad.get_numaxes() > AX_LX else 0.0
                rx = self.pad.get_axis(AX_RX) if self.pad.get_numaxes() > AX_RX else 0.0
                l2 = self.pad.get_axis(AX_L2) if self.pad.get_numaxes() > AX_L2 else 0.0
            else:
                ly = lx = rx = l2 = 0.0
            stop = (self.pad.get_numbuttons() > BTN_STOP and self.pad.get_button(BTN_STOP)) or l2 > 0.5
            if stop:
                cmd = (0.0, 0.0, 0.0)
            else:
                cmd = (-_shape_axis(ly) * STICK_VX,   # stick G haut -> avancer
                       -_shape_axis(lx) * STICK_VY,   # stick G gauche -> +y
                       -_shape_axis(rx) * STICK_WZ)   # stick D gauche -> +wz
            return cmd, now  # poll OK -> timestamp frais
        except Exception:
            return (0.0, 0.0, 0.0), now - 1.0  # pad illisible -> silence -> watchdog

    def close(self):
        try:
            self._pygame.quit()
        except Exception:
            pass


class ScriptedTeleop:
    """Pad scripté (headless) : phases (durée_s, (vx,vy,wz), live).

    live=True  : la manette "parle" (t_last_update = now).
    live=False : silence simulée (t_last_update figé) -> watchdog du runtime.
    """

    def __init__(self, phases):
        self.phases = [(float(d), tuple(c), bool(live)) for d, c, live in phases]
        self._phase_idx = 0
        self._phase_t0 = None
        self._last_live_t = 0.0
        self._cmd = (0.0, 0.0, 0.0)

    def read(self, now: float):
        if self._phase_t0 is None:
            self._phase_t0 = now
        # avance dans les phases selon le temps backend
        while (self._phase_idx < len(self.phases)
               and now - self._phase_t0 >= self.phases[self._phase_idx][0]):
            self._phase_t0 += self.phases[self._phase_idx][0]
            self._phase_idx += 1
        if self._phase_idx >= len(self.phases):
            return (0.0, 0.0, 0.0), self._last_live_t
        dur, cmd, live = self.phases[self._phase_idx]
        self._cmd = cmd
        if live:
            self._last_live_t = now
        return self._cmd, self._last_live_t

    def close(self):
        pass


class NullTeleop:
    """Aucune manette : consignes nulles, timestamp toujours frais (pas de watchdog)."""

    def read(self, now: float):
        return (0.0, 0.0, 0.0), now

    def close(self):
        pass
