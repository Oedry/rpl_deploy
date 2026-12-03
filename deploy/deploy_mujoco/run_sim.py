#!/usr/bin/env python3
"""Robot selection; default G1-D Dex1-1 / Dex2/5, legacy stack remains separate."""

import argparse
import sys


def main():
    p = argparse.ArgumentParser(
        description="Unitree G1-D Dex1-1 / Dex2/5 ou G1 bipède original", add_help=False
    )
    p.add_argument("--robot", choices=["g1d", "original"], default=None)
    args, rest = p.parse_known_args()
    # Preserve existing calls with explicit old YAML filenames.
    legacy = args.robot == "original" or (
        args.robot is None and any("rpl_lane" in a or "g1_terrain" in a for a in rest)
    )
    sys.argv = [sys.argv[0], *rest]
    if legacy:
        from run_sim_original import main as launch
    else:
        from run_g1d import main as launch
    launch()


if __name__ == "__main__":
    main()
