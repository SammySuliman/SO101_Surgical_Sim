"""One command from a contour to everything the RL task needs: plan -> (apply) -> RL data.

Training contour (the default name "current"): replaces the training data and the scene's hand pose.

    python util/prepare_contour.py util/mpcc_data/surface_path_drag_refit.json

Test trajectory (any other name): writes separate files and leaves the scene and the training data alone.

    python util/prepare_contour.py my_drawing.json --name my_drawing
      -> util/mpcc_data/placement_my_drawing.json
      -> rl/paths/my_drawing.npz             (STAGE_A2_PATH for play / evaluation / multi-path training;
                                              --held-out puts it in rl/paths/test/, out of training)
      -> rl/assets/hand_placed_my_drawing.usda  (picked automatically in play mode)

Steps (any contour JSON in HandFrame; nothing here needs Isaac Sim):
  1. util/plan_placement.py   -> placement JSON (stops if infeasible; takes about 2 minutes)
  2. util/apply_placement.py  -> sets /World/HandFrame in the scene (name "current" or --apply-scene only)
  3. rl/make_stage_a_path.py  -> two-stroke path file
  4. rl/make_hand_asset.py    -> visual hand for Isaac Lab playback

--placement EXISTING.json skips step 1 and uses an existing placement (its contour file is read from it).
See rl/README.md ("Test a new trajectory").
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
    return subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("contour", type=Path, nargs="?", help="contour JSON in HandFrame (not needed with --placement)")
    parser.add_argument("--name", default="current",
                        help='"current" = the training contour (default); anything else = a separate test trajectory')
    parser.add_argument("--placement", type=Path, help="use this existing placement instead of planning")
    parser.add_argument("--apply-scene", action="store_true", help="also move the scene's hand (always on for 'current')")
    parser.add_argument("--no-scene", action="store_true", help="never touch the scene")
    parser.add_argument("--held-out", action="store_true",
                        help="write the path to rl/paths/test/ (left out of training with STAGE_A2_PATH=.../rl/paths/*.npz)")
    args = parser.parse_args()

    training = args.name == "current"
    placement = HERE / "mpcc_data" / f"placement_{args.name}.json"
    if args.placement:
        placement = args.placement.resolve()
    else:
        if args.contour is None:
            parser.error("give a contour JSON, or --placement")
        contour = args.contour.resolve()
        try:
            contour_arg = contour.relative_to(ROOT)
        except ValueError:
            contour_arg = contour
        code = run("util/plan_placement.py", contour_arg, "--out", placement)
        if code != 0:
            data = json.loads(placement.read_text()) if placement.is_file() else {}
            print(f"\nPlanner found no feasible placement (exit {code}); violations: {data.get('violations')}")
            print("Nothing else was changed.")
            return code

    if (training or args.apply_scene) and not args.no_scene:
        if run("util/apply_placement.py", placement, "--in-place"):
            return 1
    if training:
        path_out, hand_out = ROOT / "rl/stage_a_path.npz", ROOT / "rl/assets/hand_placed.usda"
    else:
        path_dir = ROOT / "rl/paths" / ("test" if args.held_out else "")
        path_dir.mkdir(parents=True, exist_ok=True)
        path_out = path_dir / f"{args.name}.npz"
        hand_out = ROOT / "rl/assets" / f"hand_placed_{args.name}.usda"
    if run("rl/make_stage_a_path.py", "--placement", placement, "--out", path_out):
        return 1
    if run("rl/make_hand_asset.py", "--placement", placement, "--out", hand_out):
        return 1
    print(f"\nDone. Placement: {placement}\nPath file: {path_out}\nHand asset: {hand_out}")
    if not training:
        print(f"Play it:   STAGE_A2_PATH={path_out} uv run --extra isaacsim isaaclab play ... (see rl/README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
