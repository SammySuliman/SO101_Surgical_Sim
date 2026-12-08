"""Summarize evaluation runs (play with STAGE_A2_CSV) into one comparison table.

    python rl/summarize_eval.py               # every <name>.csv + <name>_episodes.csv pair in ~/eval
    python rl/summarize_eval.py ~/eval/b_original.csv ~/eval/b_mixc.csv

Per run:
  episodes                 strokes evaluated
  completed %              reached the end of the stroke (in STAGE_A2_EVAL=1 runs nothing else ends one)
  success %                completed AND stayed within OFF_PATH_MM of the path the whole stroke AND
                           never went deeper than the cap: the strict, honest success rate
  RMS / max track err      tip distance from the path, mean over episodes of the per-episode RMS and
                           the median per-episode maximum [mm]
  within cap %             steps with depth <= the cap, the band top (0.0944 mm; a tip above the skin counts)
  in band %                steps with the tip inside the depth band, 0 to 0.0944 mm INTO the skin unless the
                           run logged another band (band_low_mm / band_high_mm columns): actually cutting
  target mm                target depth into the skin (0 = on the skin)
  max depth                deepest point over steps where the tip is within OFF_PATH_MM of the path; the
                           depth is measured against the skin at the nearest path point, so it is only
                           meaningful near the path (steps farther off are counted by "off-path steps %")
  bevel                    mean and worst |bevel| [deg]
Prints a Markdown table (paste into report/skeleton.md).
"""

import argparse
import csv
import glob
import os
import statistics
import sys

CAP_MM = 0.0944
OFF_PATH_MM = 3.0


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(steps_path):
    eps_path = steps_path[:-4] + "_episodes.csv"
    if not os.path.isfile(eps_path):
        print(f"skipping {steps_path}: no {os.path.basename(eps_path)}", file=sys.stderr)
        return None
    eps, steps = read(eps_path), read(steps_path)
    if not eps or not steps:
        print(f"skipping {steps_path}: empty", file=sys.stderr)
        return None
    f = float
    completed = [int(e["completed"]) for e in eps]
    success = [int(e["completed"]) and f(e["max_tracking_error_mm"]) <= OFF_PATH_MM
               and f(e["max_depth_mm"]) <= f(e.get("band_high_mm") or CAP_MM) for e in eps]
    err = [f(s["tracking_error_mm"]) for s in steps]
    depth = [f(s["depth_mm"]) for s in steps]
    low = [f(s.get("band_low_mm") or 0.0) for s in steps]
    high = [f(s.get("band_high_mm") or CAP_MM) for s in steps]
    near = [d for d, e in zip(depth, err) if e <= OFF_PATH_MM]
    return {
        "run": os.path.basename(steps_path)[:-4],
        "episodes": len(eps),
        "completed %": 100 * sum(completed) / len(eps),
        "success %": 100 * sum(success) / len(eps),
        "RMS track err mm": statistics.mean(f(e["rms_tracking_error_mm"]) for e in eps),
        "max track err mm (median)": statistics.median(f(e["max_tracking_error_mm"]) for e in eps),
        "target mm": -f(steps[-1]["target_height_mm"]),
        "within cap %": 100 * sum(d <= h for d, h in zip(depth, high)) / len(depth),
        "in band %": 100 * sum(lo <= d <= h for d, lo, h in zip(depth, low, high)) / len(depth),
        "max depth mm (near path)": max(near) if near else float("nan"),
        "off-path steps %": 100 * (1 - len(near) / len(depth)),
        "mean abs bevel deg": statistics.mean(f(e["mean_abs_bevel_deg"]) for e in eps),
        "worst abs bevel deg": max(f(e["max_abs_bevel_deg"]) for e in eps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="*", help="per-step CSVs (default: all in ~/eval)")
    args = parser.parse_args()
    files = args.csv or sorted(p for p in glob.glob(os.path.expanduser("~/eval/*.csv")) if not p.endswith("_episodes.csv"))
    rows = [r for r in (summarize(os.path.expanduser(p)) for p in files) if r]
    if not rows:
        sys.exit("no evaluation CSVs found")
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(v if isinstance(v, str) else (str(v) if isinstance(v, int) else f"{v:.3g}")
                                for v in r.values()) + " |")


if __name__ == "__main__":
    main()
