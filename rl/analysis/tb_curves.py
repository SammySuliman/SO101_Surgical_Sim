"""Training curves from RSL-RL TensorBoard event files: CSV export and stage gates (P3-P6).

    python rl/analysis/tb_curves.py <run_dir> [<run_dir> ...] [--csv out.csv] [--last 200]

For each run folder prints, averaged over the last --last iterations, the gate metrics of the prompt:
stroke_complete (stage A gate: near the team's 88 %), max_abs_bevel_deg (~7 deg), max_path_dist_mm (small),
pct_steps_within_cap, max_depth_mm and rms_path_err_mm (stage B gates), and the mean reward / episode length.
--csv writes every scalar per iteration (one column per tag, one row per iteration, with a run column).
"""

import argparse
from pathlib import Path

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

GATES = ("Curriculum/episode_stats/stroke_complete", "Curriculum/episode_stats/stroke_fraction",
         "Curriculum/episode_stats/max_abs_bevel_deg", "Curriculum/episode_stats/max_path_dist_mm",
         "Curriculum/episode_stats/rms_path_err_mm", "Curriculum/episode_stats/max_depth_mm",
         "Curriculum/episode_stats/pct_steps_within_cap", "Curriculum/episode_stats/pct_steps_in_band",
         "Curriculum/lower_target/target_height_mm", "Train/mean_reward", "Train/mean_episode_length",
         "Policy/mean_std", "Perf/total_fps")


def load(run: Path) -> pd.DataFrame:
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    cols = {}
    for tag in acc.Tags()["scalars"]:
        events = acc.Scalars(tag)
        cols[tag] = pd.Series({e.step: e.value for e in events})
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "iteration"
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--last", type=int, default=200)
    parser.add_argument("--at", type=int, nargs="*", default=[], help="also print the gates at these iterations")
    args = parser.parse_args()
    frames = []
    for run in args.runs:
        df = load(run)
        frames.append(df.assign(run=run.name))
        tail = df.tail(args.last)
        print(f"\n== {run.name}: iterations {int(df.index.min())}-{int(df.index.max())}; mean of the last {len(tail)}")
        for tag in GATES:
            if tag in df:
                at = "  ".join(f"@{i}: {df[tag].loc[:i].tail(20).mean():.4g}" for i in args.at if i <= df.index.max())
                print(f"   {tag.split('/')[-1]:24s} {tail[tag].mean():10.4f}   {at}")
        missing = [t for t in GATES if t not in df]
        if missing:
            print(f"   (not logged: {', '.join(t.split('/')[-1] for t in missing)}; tags: {', '.join(sorted(df.columns))[:300]})")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_csv(args.csv)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
