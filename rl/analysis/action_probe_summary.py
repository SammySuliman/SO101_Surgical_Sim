"""Effective action gain of each robot / action interface, from rl/analysis/action_probe.py CSVs (P7).

For env 1+j (raw action +1 on joint j for the first HOLD control steps): the joint's change per control
step in the steady part of the hold (steps 3..HOLD-1), its total change over the hold, its further change
after the action returns to zero (coasting / overshoot), and the tip's displacement after 1 and after HOLD
control steps. For env 0 (zero action): the tip's drift over the run.

    python rl/analysis/action_probe_summary.py results/p7_action/probe_*.csv [--hold 10]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

JOINTS = ("pan", "lift", "elbow", "w_flex", "w_roll")


def summarize(path: Path, hold: int):
    df = pd.read_csv(path)
    n = sum(c.startswith("q") for c in df.columns)
    first = df.sort_values("substep").groupby(["env", "control_step"]).first().reset_index()  # q at step start
    out = []
    for j in range(n):
        e = first[first.env == 1 + j].sort_values("control_step")
        q = e[f"q{j}"].to_numpy()
        tip = e["tip_moved_mm"].to_numpy()
        steady = np.diff(q[3:hold + 1]).mean()  # per control step, steps 3..hold
        hold_change = q[hold] - q[0]
        coast = q[-1] - q[hold]
        out.append(dict(joint=JOINTS[j], rad_per_step=steady, rad_per_s=steady / 0.02, hold_change=hold_change,
                        after_release=coast, tip_mm_1step=tip[1], tip_mm_hold=tip[hold], tip_mm_end=tip[-1]))
    zero = first[first.env == 0]["tip_moved_mm"].to_numpy()
    return pd.DataFrame(out), float(zero.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--hold", type=int, default=10)
    args = parser.parse_args()
    pd.set_option("display.width", 200)
    for p in map(Path, args.csv):
        table, drift = summarize(p, args.hold)
        print(f"\n== {p.stem}   (zero-action env: tip drift max {drift:.3f} mm over the run)")
        print(table.to_string(index=False, float_format=lambda x: f"{x:9.4f}"))


if __name__ == "__main__":
    main()
