"""Export the PPO v3-realistic training curves (one CSV per stage) from the RSL-RL TensorBoard events.

    C:/so101/tools-venv/Scripts/python.exe rl/analysis/export_curves.py [--root C:/so101/IsaacLab/logs/rsl_rl/so101_incision_v3_realistic]

Writes results/ppo_training/curves_<stage>.csv (iteration + the gate metrics, reward and throughput) for each
stage (A, B, Band, Deep). A stage trained in segments (rl/train_segments.ps1) has one run folder per segment
(<timestamp>_<stage>); they are joined in time order, a later segment replacing the iterations it repeats.
Iterations are RSL-RL's cumulative counter, so a stage resumed from a checkpoint continues the previous stage's
numbering. Column "segment" = the run folder the row comes from.

A resumed process resets every environment, so for its first ~25 iterations (one 12 s episode = 600 steps =
25 iterations of 24 steps) no episode has finished and the episode statistics are not meaningful (stroke
completion 0). Those first WARMUP iterations of every resumed run folder are dropped.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from tb_curves import load  # noqa: E402

WARMUP = 30  # iterations dropped at the start of a resumed run folder

COLS = {
    "Curriculum/episode_stats/stroke_complete": "stroke_complete",
    "Curriculum/episode_stats/stroke_fraction": "stroke_fraction",
    "Curriculum/episode_stats/rms_path_err_mm": "rms_path_err_mm",
    "Curriculum/episode_stats/max_path_dist_mm": "max_path_dist_mm",
    "Curriculum/episode_stats/max_abs_bevel_deg": "max_abs_bevel_deg",
    "Curriculum/episode_stats/max_depth_mm": "max_depth_mm",
    "Curriculum/episode_stats/pct_steps_within_cap": "pct_steps_within_cap",
    "Curriculum/episode_stats/pct_steps_in_band": "pct_steps_in_band",
    "Curriculum/lower_target/target_height_mm": "target_height_mm",
    "Train/mean_reward": "mean_reward",
    "Train/mean_episode_length": "mean_episode_length",
    "Policy/mean_std": "policy_std",
    "Perf/total_fps": "env_steps_per_s",
    "Perf/collection_time": "collection_s",
    "Perf/learning_time": "learning_s",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("C:/so101/IsaacLab/logs/rsl_rl/so101_incision_v3_realistic"))
    args = p.parse_args()
    out_dir = REPO / "results" / "ppo_training"
    out_dir.mkdir(parents=True, exist_ok=True)
    for stage in ("A", "B", "Band", "Deep"):
        runs = sorted(d for d in args.root.glob(f"*_{stage}") if d.is_dir())
        if not runs:
            continue
        parts = []
        for run in runs:
            df = load(run)
            keep = {k: v for k, v in COLS.items() if k in df.columns}
            df = df[list(keep)].rename(columns=keep)
            if "stroke_complete" in df:
                df = df[df.stroke_complete.notna()]
            if len(df) and df.index.min() > 0:  # resumed from a checkpoint
                df = df[df.index >= df.index.min() + WARMUP]
            df["segment"] = run.name
            parts.append(df)
        df = pd.concat(parts)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.index.name = "iteration"
        out = out_dir / f"curves_{stage}.csv"
        df.to_csv(out, float_format="%.5g")
        print(f"{stage}: {len(runs)} run folder(s), iterations {df.index.min()}-{df.index.max()} -> {out}")


if __name__ == "__main__":
    main()
