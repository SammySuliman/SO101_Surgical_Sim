"""One command from a contour to everything the RL task needs: plan -> apply -> RL data.

    python util/prepare_contour.py util/mpcc_data/surface_path_drag_refit.json \
        [--name current] [--scene-out so101_surgical_sim.usd | --no-scene]

Steps (any contour JSON in HandFrame; nothing here needs Isaac Sim):
  1. util/plan_placement.py   -> util/mpcc_data/placement_<name>.json (stops if infeasible)
  2. util/apply_placement.py  -> sets /World/HandFrame in the scene (in place by default)
  3. rl/make_stage_a_path.py  -> rl/stage_a_path.npz (two strokes, placed hand)
  4. rl/make_hand_asset.py    -> rl/assets/hand_placed.usda (visual hand for Isaac Lab playback)

Then check in Isaac Sim (util/check_placement_in_isaac.py) and train
IsaacContrib-Incision-StageA-TwoStroke-SO101 (see rl/README.md).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run(*cmd):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    result = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("contour", type=Path)
    parser.add_argument("--name", default="current", help="placement file suffix (placement_<name>.json)")
    parser.add_argument("--scene-out", type=Path, help="write a placed copy of the scene here instead of in place")
    parser.add_argument("--no-scene", action="store_true", help="do not touch the scene")
    parser.add_argument("--stage-a-out", type=Path, default=ROOT / "rl/stage_a_path.npz")
    args = parser.parse_args()

    contour = args.contour.resolve()
    try:
        contour_arg = contour.relative_to(ROOT)
    except ValueError:
        contour_arg = contour
    placement = HERE / "mpcc_data" / f"placement_{args.name}.json"
    code = run("util/plan_placement.py", contour_arg, "--out", placement)
    if code != 0:
        data = json.loads(placement.read_text()) if placement.is_file() else {}
        print(f"\nPlanner found no feasible placement (exit {code}); violations: {data.get('violations')}")
        print("Nothing else was changed.")
        return code
    if not args.no_scene:
        scene = ["--out", args.scene_out] if args.scene_out else ["--in-place"]
        if run("util/apply_placement.py", placement, *scene):
            return 1
    if run("rl/make_stage_a_path.py", "--placement", placement, "--out", args.stage_a_out):
        return 1
    if run("rl/make_hand_asset.py", "--placement", placement):
        return 1
    print(f"\nDone. Placement: {placement}\nRL data: {args.stage_a_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
