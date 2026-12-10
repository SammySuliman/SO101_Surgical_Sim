"""Summarize the P8 Isaac Lab check-evaluation of one stage (rl/analysis/run_p8.ps1) with rl/summarize_eval.py's
definitions (the ones behind the preliminary report's Table II) into results/ppo_training/p8_<stage>.csv.

    C:/so101/tools-venv/Scripts/python.exe rl/analysis/p8_summary.py --stage Band [--checkpoint <model_N.pt>]

Columns: depth (A for Band, B for Deep, "stage A"/"stage B" for the curriculum stages), contour ("training", "training + F", "unseen", "unseen + F"; F = the depth
safety filter), episodes, distinct (episodes with distinct rounded outcomes: a deterministic replay repeats them),
completed_pct, success_pct (completed, <= 3 mm off the path, never past the cap), rms_mm, max_track_mm (median),
band_pct, within_cap_pct, max_mm (deepest near the path, tangent-plane depth), worst_bevel_deg, checkpoint.
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "rl"))
from summarize_eval import summarize  # noqa: E402

NAMES = {"training": "training", "training_filter": "training + F", "unseen": "unseen", "unseen_filter": "unseen + F"}


def distinct(eps_csv):
    with open(eps_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    return len({(e.get("path"), e["completed"], round(float(e["rms_tracking_error_mm"]), 3),
                 round(float(e["max_depth_mm"]), 3)) for e in rows})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("A", "B", "Band", "Deep"))
    p.add_argument("--checkpoint", default="")
    args = p.parse_args()
    rows = []
    for key, name in NAMES.items():
        steps = REPO / "results" / "p8_isaaclab" / f"{args.stage.lower()}_{key}.csv"
        if not steps.is_file():
            continue
        s = summarize(str(steps))
        if s is None:
            continue
        rows.append({"depth": {"Band": "A", "Deep": "B"}.get(args.stage, f"stage {args.stage}"), "contour": name, "episodes": s["episodes"],
                     "distinct": distinct(str(steps)[:-4] + "_episodes.csv"),
                     "completed_pct": s["completed %"], "success_pct": s["success %"], "rms_mm": s["RMS track err mm"],
                     "max_track_mm": s["max track err mm (median)"], "band_pct": s["in band %"],
                     "within_cap_pct": s["within cap %"], "max_mm": s["max depth mm (near path)"],
                     "worst_bevel_deg": s["worst abs bevel deg"], "checkpoint": Path(args.checkpoint).name})
    if not rows:
        sys.exit("no P8 CSVs found")
    out = REPO / "results" / "ppo_training" / f"p8_{args.stage}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, float_format="%.4g")
    print(df.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
