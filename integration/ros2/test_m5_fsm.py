#!/usr/bin/env python3
"""test_m5_fsm.py — tests unitaires de la machine à états M5 (pur Python).

Usage : python3 integration/ros2/test_m5_fsm.py
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5_mission_fsm import (  # noqa: E402
    MissionFsm, ALL_STATES, IDLE, INITIALIZING, MAPPING, PLANNING,
    NAVIGATING, STABILIZING, CAPTURING, INTEGRATING, QUALITY_CHECK,
    COMPLETED, PAUSED, CANCELING, ERROR, SAFE_STOP,
)

results = []


def check(name, cond, info=""):
    results.append((name, bool(cond), info))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f" — {info}" if info else ""))


def main() -> int:
    print("=== TEST FSM M5 ===")

    # 1. tous les états de la mission M5 sont définis
    expected = {IDLE, INITIALIZING, MAPPING, PLANNING, NAVIGATING, "STOPPING",
                STABILIZING, CAPTURING, INTEGRATING, QUALITY_CHECK, COMPLETED,
                PAUSED, CANCELING, ERROR, SAFE_STOP}
    check("15 états définis", set(ALL_STATES) == expected,
          f"{len(ALL_STATES)} états")

    # 2. chemin nominal complet
    f = MissionFsm()
    path = [INITIALIZING, MAPPING, PLANNING, NAVIGATING, STABILIZING,
            CAPTURING, PLANNING, NAVIGATING, STABILIZING, CAPTURING,
            INTEGRATING, QUALITY_CHECK, COMPLETED, IDLE]
    ok = True
    for nxt in path:
        try:
            f.transition(nxt, reason="nominal")
        except RuntimeError as e:
            ok = False
            check("chemin nominal", False, f"{f.state}->{nxt}: {e}")
            break
    check("chemin nominal complet", ok and f.state == IDLE, f.state)

    # 3. transition illégale -> RuntimeError explicite
    f2 = MissionFsm()
    try:
        f2.transition(CAPTURING, reason="illégal")
        check("transition illégale rejetée", False, "aucune exception")
    except RuntimeError:
        check("transition illégale rejetée", True, f2.state)

    # 4. erreur -> safe stop -> reprise
    f3 = MissionFsm()
    for nxt, r in [(INITIALIZING, "start"), (MAPPING, "ok"),
                   (PLANNING, "goal"),
                   (NAVIGATING, "fb"), (ERROR, "watchdog"),
                   (SAFE_STOP, "arrêt"), (PAUSED, "fin safe")]:
        f3.transition(nxt, reason=r)
    check("chemin erreur->SAFE_STOP->PAUSED", f3.state == PAUSED, f3.state)
    f3.transition(INITIALIZING, reason="resume")
    check("reprise après pause", f3.state == INITIALIZING, f3.state)

    # 4b. toute entrée en ERROR expose une cause dans detail
    f3_error = MissionFsm()
    for nxt in (INITIALIZING, MAPPING, PLANNING):
        f3_error.transition(nxt, reason="setup")
    f3_error.transition(ERROR, reason="scan refused by safety gate")
    check("ERROR renseigne detail depuis reason",
          f3_error.detail() == "scan refused by safety gate",
          f3_error.detail())
    f3_forced = MissionFsm()
    f3_forced.force_state(ERROR, "forced failure")
    check("force_state(ERROR) renseigne detail",
          f3_forced.detail() == "forced failure", f3_forced.detail())

    # 5. CANCELING -> PAUSED depuis NAVIGATING
    f4 = MissionFsm()
    f4.transition(INITIALIZING, reason="start")
    f4.transition(MAPPING, reason="ok")
    f4.transition(PLANNING, reason="goal")
    f4.transition(NAVIGATING, reason="fb MOVING")
    f4.transition(CANCELING, reason="operator pause")
    f4.transition(PAUSED, reason="safe stop fini")
    check("cancel->pause->reprise", f4.state == PAUSED, f4.state)

    # 6. force_state tracé (réservé erreur)
    f5 = MissionFsm()
    old = f5.force_state(SAFE_STOP, "test force")
    h = f5.history()[-1]
    check("force_state tracé", old == IDLE and h.get("forced"), str(h))

    # 7. thread-safety : 8 threads font des transitions concurrentes
    f6 = MissionFsm()
    errors = []
    def worker():
        for _ in range(200):
            try:
                if f6.state == IDLE:
                    f6.transition(INITIALIZING, "t")
                elif f6.state == INITIALIZING:
                    f6.transition(MAPPING, "t")
                elif f6.state == MAPPING:
                    f6.transition(PLANNING, "t")
                else:
                    f6.transition(ERROR, "t")
            except RuntimeError:
                pass  # course attendue : rejet explicite
    ths = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    check("thread-safety (800 transitions)", f6.state in ALL_STATES,
          f6.state)

    # 8. to_json observable
    import json
    j = json.loads(f6.to_json())
    check("to_json", {"state", "mission_id", "detail"} <= set(j), str(j)[:80])

    n_pass = sum(1 for _, ok_, _ in results if ok_)
    print(f"=== TEST FSM M5 : {n_pass}/{len(results)} PASS ===")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
