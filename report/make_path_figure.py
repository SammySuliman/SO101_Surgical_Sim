"""Incision path figure (top-down, HandFrame) and a dense world-frame contour for RL.

Run from the repo root:
  uv run --with numpy --with scipy --with matplotlib --with usd-core python report/make_path_figure.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "util"))
from check_contour_surface import load_hand_triangles  # noqa: E402
from contour_reference import ContourReference  # noqa: E402

HAND_FRAME_OFFSET = np.array([0.0, -0.210, 0.0299])  # /World/HandFrame in world (no rotation)
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)

curve = ContourReference.from_json(ROOT / "util/mpcc_data/surface_path_drag_refit.json")
s = np.linspace(0, 1, 500, endpoint=False)
path = curve.position(s)  # HandFrame, metres
np.save(OUT / "contour_world_500.npy", path + HAND_FRAME_OFFSET)

tris = load_hand_triangles(ROOT / "so101_surgical_sim.usd")
mm = 1000

fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(5.5, 3.2), constrained_layout=True,
                                         gridspec_kw={"width_ratios": [1, 1.5]})
for ax in (ax_full, ax_zoom):
    ax.add_collection(PolyCollection(tris[:, :, :2] * mm, facecolor="0.85", edgecolor="0.75", linewidth=0.1))
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm, HandFrame)")
ax_full.set_ylabel("y (mm, HandFrame)")
ax_full.autoscale_view()
ax_full.plot(*(np.vstack([path, path[:1]])[:, :2] * mm).T, color="C3", lw=1.2)
ax_full.set_title("Hand, top-down")

line = ax_zoom.scatter(*(path[:, :2] * mm).T, c=path[:, 2] * mm, s=4, cmap="viridis")
ax_zoom.plot(*(path[0, :2] * mm), "ko", ms=5, label="start (s = 0)")
t = curve.tangent(0)[:2]
ax_zoom.annotate("", xy=(path[0, :2] + 3e-3 * t) * mm, xytext=path[0, :2] * mm,
                 arrowprops=dict(arrowstyle="->", lw=1.2))
pad = 4
ax_zoom.set_xlim(path[:, 0].min() * mm - pad, path[:, 0].max() * mm + pad)
ax_zoom.set_ylim(path[:, 1].min() * mm - pad, path[:, 1].max() * mm + pad)
ax_zoom.set_title(f"Incision contour ({curve.length_m() * mm:.1f} mm lap)")
ax_zoom.legend(loc="lower right", fontsize=7)
fig.colorbar(line, ax=ax_zoom, label="z (mm, HandFrame)")
fig.savefig(OUT / "incision_path.png", dpi=300)

ext = path.max(0) - path.min(0)
print(f"lap length {curve.length_m() * mm:.1f} mm; extent x {ext[0]*mm:.1f} y {ext[1]*mm:.1f} mm; "
      f"z {path[:, 2].min()*mm:.1f}-{path[:, 2].max()*mm:.1f} mm")
print(f"saved {OUT / 'incision_path.png'} and contour_world_500.npy {path.shape}")
