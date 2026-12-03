"""RL loop diagram for the report.

  uv run --no-project --with matplotlib python report/make_rl_loop_diagram.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report_figures" / "rl_loop.png"

BOXES = {
    "policy": (0.18, 0.75, "PPO policy\n(RSL-RL, MLP)"),
    "sim": (0.82, 0.75, "Isaac Lab sim\nSO-101 + scalpel + hand\n(1024–4096 envs)"),
    "state": (0.82, 0.22, "Tip pose (HandFrame)\ndepth = −SDF(tip)\nprogress s on contour"),
    "obs": (0.18, 0.22, "Observation + reward\nnext path points, normal,\ndepth band, jerk, lap bonus"),
}
ARROWS = [
    ("policy", "sim", "Δ joint positions (5 arm joints,\ngripper locked)"),
    ("sim", "state", "joint state →\nforward kinematics"),
    ("state", "obs", "3D SDF grid lookup\n(trilinear, torch)"),
    ("obs", "policy", "obs, reward,\ndone"),
]
W, H = 0.34, 0.26

fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
for x, y, text in BOXES.values():
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.01",
                                facecolor="#E8EEF5", edgecolor="#33475B", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=5.6)


def edge(a, b):
    (xa, ya, _), (xb, yb, _) = BOXES[a], BOXES[b]
    if ya == yb:  # horizontal
        d = 1 if xb > xa else -1
        return (xa + d * W / 2, ya), (xb - d * W / 2, yb)
    d = 1 if yb > ya else -1
    return (xa, ya + d * H / 2), (xb, yb - d * H / 2)


for a, b, label in ARROWS:
    start, end = edge(a, b)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#33475B"))
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    horizontal = start[1] == end[1]
    if horizontal:  # label above the top row / below the bottom row, clear of the boxes
        top = my > 0.5
        ax.text(mx, my + (H / 2 + 0.02 if top else -H / 2 - 0.02), label, ha="center",
                va="bottom" if top else "top", fontsize=5, color="#33475B")
    else:
        ax.text(mx + 0.02, my, label, ha="left", va="center", fontsize=5, color="#33475B")

fig.savefig(OUT, dpi=300, bbox_inches="tight")
print(f"saved {OUT}")
