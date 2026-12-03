"""Plot mean reward and episode length from the latest RSL-RL run of an experiment.

  uv run --no-project --with tensorboard --with matplotlib python report/make_reward_figure.py [experiment]
  experiment: so101_keyboard_typing (default) or reach_franka
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

experiment = sys.argv[1] if len(sys.argv) > 1 else "so101_keyboard_typing"
LOGS = Path(r"C:\dev\IsaacLab\logs\rsl_rl") / experiment
OUT = Path(__file__).resolve().parents[1] / "report_figures" / f"{experiment}_reward.png"

run = max((p for p in LOGS.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
acc = EventAccumulator(str(run)).Reload()
tags = acc.Tags()["scalars"]
reward_tag = next(t for t in tags if t.endswith("mean_reward"))
length_tag = next(t for t in tags if t.endswith("mean_episode_length"))

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), constrained_layout=True)
for ax, tag, label in zip(axes, (reward_tag, length_tag), ("Mean episode reward", "Mean episode length (steps)")):
    events = acc.Scalars(tag)
    ax.plot([e.step for e in events], [e.value for e in events], lw=1)
    ax.set(xlabel="PPO iteration", ylabel=label)
    ax.grid(alpha=0.3)
fig.savefig(OUT, dpi=300)

r = acc.Scalars(reward_tag)
print(f"run {run.name}: {len(r)} iterations, reward {r[0].value:.2f} -> {r[-1].value:.2f}")
print(f"saved {OUT}")
