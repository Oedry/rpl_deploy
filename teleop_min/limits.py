"""§9 : bornes de consignes hackathon G1 — UNE SEULE source partagée
(importée par runtime.py, teleop.py, gamepad_conditioning.py)."""

VX_MIN, VX_MAX = 0.0, 0.3    # pas de recul (vx >= 0), vx <= 0,3 m/s
VY_MIN, VY_MAX = -0.3, 0.3   # vy dans [-0,3 ; 0,3]
WZ_MIN, WZ_MAX = -0.8, 0.8   # wz inchangé
