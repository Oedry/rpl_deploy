"""
teleop_pad.py — adaptateur « manette » alimenté par la téléopération web (ROS 2).

LocomotionController lit une manette façon pygame (get_axis / get_button /
get_hat). Plutôt que de modifier ce contrôleur, on enveloppe sa manette :

  * tant que /g1/cmd_vel est frais (watchdog) : les axes LX / LY / RX sont
    calculés à partir de la vitesse demandée, en inversant exactement
    shape_axis() (zone morte + renormalisation) et le signe de
    _read_pad_to_target() ; le contrôleur retrouve donc la vitesse demandée,
    bornée par SON max_cmd, avec ses rampes et son frein de station ;
  * arrêt d'urgence -> axe L2 = 1.0 : c'est l'arrêt doux déjà câblé du contrôleur ;
  * sinon (serveur arrêté) : comportement d'origine, manette physique ou factice.

Les boutons de la manette physique (A = arrêt doux, Start = quitter...) restent actifs.
"""

from __future__ import annotations


def axis_from_target(v: float, vmax: float, deadzone: float) -> float:
    """
    Axe brut a tel que  -shape_axis(a, deadzone) * vmax == v.
    shape_axis(a) = (a - sign(a)*dz) / (1 - dz)   pour |a| >= dz, 0 sinon.
    """
    if vmax <= 1e-9:
        return 0.0
    s = -v / vmax                       # valeur voulue après shape_axis, dans [-1, 1]
    s = max(-1.0, min(1.0, s))
    if abs(s) < 1e-6:
        return 0.0
    sign = 1.0 if s > 0 else -1.0
    return sign * (deadzone + abs(s) * (1.0 - deadzone))


class RosTwistPad:
    def __init__(self, base_pad, source, max_cmd, deadzone: float,
                 ax_lx: int, ax_ly: int, ax_rx: int, ax_l2: int):
        self._base = base_pad
        self._src = source
        self._max = [float(max_cmd[0]), float(max_cmd[1]), float(max_cmd[2])]
        self._dz = float(deadzone)
        self._ax = {"lx": ax_lx, "ly": ax_ly, "rx": ax_rx, "l2": ax_l2}
        self._was_active = False

    def __getattr__(self, name):          # init(), etc. -> manette de base
        return getattr(self._base, name)

    def _active(self) -> bool:
        a = self._src.active()
        if a != self._was_active:
            self._was_active = a
            print("[TELEOP] commande web " + ("ACTIVE : manette/clavier web prioritaires"
                  if a else "perdue : retour à la manette locale (ou arrêt)"), flush=True)
        return a

    def get_name(self):
        return f"{self._base.get_name()} + téléop web"

    def get_numaxes(self):
        return max(int(self._base.get_numaxes()), 4)

    def get_numhats(self):
        return 0 if self._active() else self._base.get_numhats()

    def get_hat(self, i):
        return (0, 0) if self._active() else self._base.get_hat(i)

    def get_numbuttons(self):
        return self._base.get_numbuttons()

    def get_button(self, i):
        return self._base.get_button(i)

    def get_axis(self, i):
        if not self._active():
            return self._base.get_axis(i) if i < self._base.get_numaxes() else 0.0
        if i == self._ax["l2"]:
            if self._src.estop():
                return 1.0                       # arrêt doux du contrôleur
            return self._base.get_axis(i) if i < self._base.get_numaxes() else -1.0
        vx, vy, wz = self._src.velocity()
        if i == self._ax["ly"]:
            return axis_from_target(vx, self._max[0], self._dz)
        if i == self._ax["lx"]:
            return axis_from_target(vy, self._max[1], self._dz)
        if i == self._ax["rx"]:
            return axis_from_target(wz, self._max[2], self._dz)
        return self._base.get_axis(i) if i < self._base.get_numaxes() else 0.0
