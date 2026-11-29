#!/usr/bin/env python3
# joystick_discover.py — découverte des axes/boutons de la manette.
# MÊME mécanisme SDL que deploy_mujoco_pad.py :
#   - défaut : driver vidéo "dummy" (pas de fenêtre)
#   - axes figés à 0 malgré le stick ? -> relancer avec :
#       PAD_NO_SDL_DUMMY=1 python3 joystick_discover.py
#   - ou version-agnostique : SDL_VIDEODRIVER=x11 python3 joystick_discover.py
# Règle : si la découverte réagit, le pad réagira aussi.
# Si le nom affiché n'est pas ta manette : remplacer Joystick(0) par Joystick(1)
# (la numérotation de pygame n'est pas forcément celle de /dev/input/js* :
# fie-toi au NOM affiché, pas à l'indice).
import os
import sys
import time

if os.environ.get("PAD_NO_SDL_DUMMY", "0") != "1":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

pygame.init()
pygame.joystick.init()
if pygame.joystick.get_count() == 0:
    print("Aucune manette. Verifier : ls /dev/input/js*")
    sys.exit(1)
pad = pygame.joystick.Joystick(0)
pad.init()
print(f"{pad.get_name()} — {pad.get_numaxes()} axes, {pad.get_numbuttons()} boutons")
print("Bouge chaque stick/gachette, repere l'indice qui bouge. Ctrl+C pour sortir.")
try:
    while True:
        pygame.event.pump()
        axes = [round(pad.get_axis(i), 2) for i in range(pad.get_numaxes())]
        hats = [pad.get_hat(i) for i in range(pad.get_numhats())]
        btns = [i for i in range(pad.get_numbuttons()) if pad.get_button(i)]
        print(f"\raxes={axes} hats={hats} boutons={btns}   ", end="", flush=True)
        time.sleep(0.05)
except KeyboardInterrupt:
    print("\nFin.")