"""E3/E4/E9: one analyzer for every table and figure, from the committed logs in results/eval/.

    C:/so101/tools-venv/Scripts/python.exe eval/analyze.py [--groups main_mpcc main_ppo_A ...] [--workers 12]
    [--root results/eval_v4]   (default: the tissue v4 evaluation; results/eval = the earlier runs without force)

Per run (results/eval/<group>/<name>.csv + _episodes.csv), it recomputes post hoc from the logged poses:
* the contour error to the continuous (piecewise-linear, 0.18 mm samples) lifted path, instead of the
  tracker's distance to the nearest sample;
* the exact-SDF depth (E4) of the tip and of the whole scalpel, with the hand-mesh signed distance MPCC
  uses (util/hand_signed_distance.py) and the scene geometry dumped by the runner
  (eval/geometry/scene_geometry.npz). Scalpel: the tip plus the 5 tool-mesh vertices lowest along the
  local skin normal at each step (as SO101MPCC's depth rows), evaluated exactly. Runs whose "scalpel" column
  is "ppo_standin_v1" (sim_runner --scalpel shared, the default since the integration branch) use the shared
  scalpel of rl/so101_incision/scalpel_tissue.py at the stroke's blade mount instead of the scene mesh.
Results are cached per run as <name>_post.csv (one row per logged step). Then it writes, under
results/eval/summary/: episodes_all.csv, table_main.{md,csv}, table_ablation.{md,csv}, and figures.

Success definitions (docs/EVALUATION.md):
* completed: the stroke tracker reported the stroke done before the 20 s time-out;
* strict: completed, the tip within 3 mm of the path at every step (continuous contour error), and the
  exact-SDF tip depth never past the cap (only steps within 3 mm of the path count for depth, as in PPO's stats);
* blade-compliant: strict, and |bevel| <= 10 deg, |edge yaw| <= 10 deg, |lean| <= 30 deg at every step.
Secondary, labelled as such wherever reported (never in place of the definitions above):
* strict after 0.5 s: as strict, but the depth cap is checked only from t = 0.5 s on, i.e. after the initial
  approach from a perturbed start (S2); it separates start-up overshoot from depth errors during the cut;
* tip jitter: RMS distance of the tip (HandFrame) from its own 5-sample (100 ms) centred moving average,
  a measure of high-frequency oscillation that the RMS contour error mixes with slow drift.
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "util"))

from common import DEPTH_SPECS, load_strokes, quat_wxyz_to_matrix  # noqa: E402

RESULTS = REPO / "results" / "eval_v4"  # --root
SUMMARY = RESULTS / "summary"
NEAR_M = 0.003
TRANSIENT_S = 0.5
ABL_S2_STARTS = 16  # S2 starts per stroke in the ablation runs (eval/run_matrix.py)
LIMITS = {"bevel": 10.0, "edge_yaw": 10.0, "lean": 30.0}
_FIELD = None
_GEOM = None
_PATHS = {}


def _init():
    global _FIELD, _GEOM
    from hand_signed_distance import HandSignedDistance

    g = np.load(HERE / "geometry" / "scene_geometry.npz")
    _FIELD = HandSignedDistance(g["hand_triangles"])
    _GEOM = {"tool": np.unique(g["tool_triangles_tip"].reshape(-1, 3), axis=0), "t2g": g["tip_to_gripper"][:3, :3]}


_SHARED = {}


def _tool(scalpel, shape, stroke):
    """Scalpel points in the tip frame: the scene mesh, or the shared PPO stand-in at this stroke's mount."""
    if not isinstance(scalpel, str) or scalpel in ("", "scene"):
        return _GEOM["tool"]
    key = (shape, stroke)
    if key not in _SHARED:
        sys.path.insert(0, str(REPO / "rl" / "so101_incision"))
        import scalpel_tissue

        if scalpel != scalpel_tissue.SCALPEL_NAME:
            raise ValueError(f"unknown scalpel {scalpel!r} (this checkout has {scalpel_tissue.SCALPEL_NAME!r})")
        _SHARED[key] = scalpel_tissue.scalpel_points_tip(load_strokes(shape)[stroke - 1].mount)[1:]
    return _SHARED[key]


def _path(shape, stroke, depth):
    key = (shape, stroke, depth)
    if key not in _PATHS:
        p = load_strokes(shape)[stroke - 1]
        _PATHS[key] = p.surface + DEPTH_SPECS[depth].lift * p.normal
    return _PATHS[key]


def _segment_distance(points, path, idx):
    """Distance of each point to the polyline path near its tracker index (continuous contour error)."""
    out = np.empty(len(points))
    last = len(path) - 1
    for i, (p, k) in enumerate(zip(points, idx)):
        lo, hi = max(0, k - 20), min(last, k + 20)
        a, b = path[lo:hi], path[lo + 1:hi + 1]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18), 0, 1)
        out[i] = np.sqrt(((a + t[:, None] * ab - p) ** 2).sum(1)).min() if hi > lo else np.linalg.norm(path[lo] - p)
    return out


def post_process(step_csv: str) -> str:
    """Per-step continuous contour error and exact-SDF depths for one run; cached as <name>_post.csv."""
    step_csv = Path(step_csv)
    out = step_csv.with_name(step_csv.stem + "_post.csv")
    if out.is_file() and out.stat().st_mtime >= step_csv.stat().st_mtime:
        return str(out)
    if _FIELD is None:
        _init()
    d = pd.read_csv(step_csv)
    if "scalpel" not in d.columns:  # logs from before the shared scalpel
        d["scalpel"] = "scene"
    rows = []
    for (ep, shape, stroke, depth), g in d.groupby(["episode", "shape", "stroke", "depth_spec"], sort=False):
        path = _path(shape, int(stroke), depth)
        tool = _tool(g["scalpel"].iloc[0], shape, int(stroke))
        tip_h = g[["tip_hx", "tip_hy", "tip_hz"]].to_numpy()
        idx = np.rint(g["progress"].to_numpy() * (len(path) - 1)).astype(int)
        contour = _segment_distance(tip_h, path, idx)
        grip = g[["grip_qw", "grip_qx", "grip_qy", "grip_qz"]].to_numpy()
        hand_q = g[["hand_qw", "hand_qx", "hand_qy", "hand_qz"]].to_numpy()
        hand_t = g[["hand_x", "hand_y", "hand_z"]].to_numpy()
        tip_w = g[["tip_x", "tip_y", "tip_z"]].to_numpy()
        sdf_tip = np.empty(len(g))
        sdf_body = np.empty(len(g))
        for i in range(len(g)):
            value, grad = _FIELD.value_and_gradient(tip_h[i])
            sdf_tip[i] = value
            if value > 0.002:  # tip > 2 mm outside the skin: the scalpel is too
                sdf_body[i] = value
                continue
            r_hand = quat_wxyz_to_matrix(hand_q[i])
            r_tip = quat_wxyz_to_matrix(grip[i]) @ _GEOM["t2g"]
            verts_h = ((tip_w[i] + tool @ r_tip.T) - hand_t[i]) @ r_hand
            low = np.argsort((verts_h - tip_h[i]) @ grad)[:5]
            sdf_body[i] = min(value, *(_FIELD(v) for v in verts_h[low]))
        rows.append(pd.DataFrame({"episode": g["episode"].to_numpy(), "time_s": g["time_s"].to_numpy(),
                                  "contour_mm": 1000 * contour, "sdf_depth_mm": -1000 * sdf_tip,
                                  "body_depth_mm": -1000 * sdf_body}))
    pd.concat(rows).to_csv(out, index=False, float_format="%.5f")
    return str(out)


def episode_metrics(step_csv: Path) -> pd.DataFrame:
    eps = pd.read_csv(step_csv.with_name(step_csv.stem + "_episodes.csv"))
    d = pd.read_csv(step_csv)
    post = pd.read_csv(step_csv.with_name(step_csv.stem + "_post.csv"))
    d = d.reset_index(drop=True).join(post[["contour_mm", "sdf_depth_mm", "body_depth_mm"]])
    out = []
    for _, e in eps.iterrows():
        g = d[d.episode == e.episode]
        spec = DEPTH_SPECS[e.depth_spec]
        cap, low = 1000 * spec.band_high, 1000 * spec.band_low
        near = g.contour_mm <= 1000 * NEAR_M
        depth_near = g.sdf_depth_mm[near]
        body_near = g.body_depth_mm[near]
        depth_late = g.sdf_depth_mm[near & (g.time_s >= TRANSIENT_S)]
        tip = g[["tip_hx", "tip_hy", "tip_hz"]].to_numpy()
        smooth = pd.DataFrame(tip).rolling(5, center=True).mean().to_numpy()
        dev = np.linalg.norm(tip - smooth, axis=1)
        dev = dev[np.isfinite(dev)]
        row = e.to_dict()
        if "mpcc-track" in step_csv.stem:  # runs made before the runner labelled this variant itself
            row["controller"] = "mpcc_track"
        row.update(
            group=step_csv.parent.name, run=step_csv.stem, steps=len(g),
            rms_contour_mm=float(np.sqrt((g.contour_mm ** 2).mean())), max_contour_mm=float(g.contour_mm.max()),
            max_lag_mm_abs=float(g.lag_mm.abs().max()),
            max_sdf_depth_mm=float(depth_near.max()) if len(depth_near) else float("nan"),
            max_body_depth_mm=float(body_near.max()) if len(body_near) else float("nan"),
            max_sdf_depth_late_mm=float(depth_late.max()) if len(depth_late) else float("nan"),
            jitter_mm=float(1000 * np.sqrt((dev ** 2).mean())) if len(dev) else float("nan"),
            pct_in_band_sdf=float(100 * ((depth_near >= low) & (depth_near <= cap)).sum() / max(1, len(g))),
            pct_over_cap_sdf=float(100 * (depth_near > cap).sum() / max(1, len(g))),
            max_bevel=float(g.bevel_deg.abs().max()), max_yaw=float(g.edge_yaw_deg.abs().max()),
            max_lean=float(g.lean_deg.abs().max()))
        row["completed"] = int(e.end_reason == "stroke_done")
        row["strict"] = int(row["completed"] and row["max_contour_mm"] <= 1000 * NEAR_M
                            and not (row["max_sdf_depth_mm"] > cap))
        row["strict_late"] = int(row["completed"] and row["max_contour_mm"] <= 1000 * NEAR_M
                                 and not (row["max_sdf_depth_late_mm"] > cap))
        row["blade_ok"] = int(row["max_bevel"] <= LIMITS["bevel"] and row["max_yaw"] <= LIMITS["edge_yaw"]
                              and row["max_lean"] <= LIMITS["lean"])
        row["blade_compliant"] = int(row["strict"] and row["blade_ok"])
        out.append(row)
    return pd.DataFrame(out)


def summarize(df: pd.DataFrame, keys) -> pd.DataFrame:
    def agg(g):
        outcome = g[["progress", "rms_contour_mm", "max_sdf_depth_mm"]].round(4).astype(str).agg("|".join, axis=1)
        r = {
            "episodes": len(g), "distinct_outcomes": outcome.nunique(),
            "completed_%": 100 * g.completed.mean(), "strict_%": 100 * g.strict.mean(),
            "blade_compliant_%": 100 * g.blade_compliant.mean(),
            "strict_after_0.5s_%": 100 * g.strict_late.mean(),
            "rms_contour_mm_mean": g.rms_contour_mm.mean(), "rms_contour_mm_p95": g.rms_contour_mm.quantile(.95),
            "max_contour_mm": g.max_contour_mm.max(), "max_lag_mm": g.max_lag_mm.max(),
            "max_tip_depth_mm": g.max_sdf_depth_mm.max(), "median_max_tip_depth_mm": g.max_sdf_depth_mm.median(),
            "max_body_depth_mm": g.max_body_depth_mm.max(),
            "max_tip_depth_after_0.5s_mm": g.max_sdf_depth_late_mm.max(),
            "median_max_tip_depth_after_0.5s_mm": g.max_sdf_depth_late_mm.median(),
            "in_band_%_mean": g.pct_in_band_sdf.mean(), "tip_jitter_mm_mean": g.jitter_mm.mean(),
            "over_cap_%_mean": g.pct_over_cap_sdf.mean(),
            "max_bevel_deg": g.max_bevel.max(), "max_yaw_deg": g.max_yaw.max(), "max_lean_deg": g.max_lean.max(),
            "completion_s_mean": g.completion_time_s.mean(),
            "peak_qd_rad_s": g[[f"peak_qd{j}" for j in range(5)]].max().max(),
            "peak_wrist_roll_qd": g.peak_qd4.max(),
            "compute_ms_mean": g.compute_ms_mean.mean(), "compute_ms_p95": g.compute_ms_p95.max(),
            "compute_ms_max": g.compute_ms_max.max(), "filter_steps_mean": g.filter_steps.mean(),
            "fallbacks": g.fallback_count.sum(),
        }
        return pd.Series(r)

    return df.groupby(keys, sort=True).apply(agg, include_groups=False).reset_index()


def to_markdown(t: pd.DataFrame, path: Path, title: str):
    cols = list(t.columns)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) and abs(v) < 100 else (f"{v:.1f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in t.itertuples(index=False)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def figures(df: pd.DataFrame, groups):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = SUMMARY / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"mpcc": "#57068c", "ppo": "#e07b00", "ppo_safe": "#2a9d8f", "ppo_safetrained": "#c0392b"}
    # S1 traces along s: contour error, exact depth, bevel / yaw / lean, per depth spec and stroke
    for depth in ("A", "B"):
        runs = [(c, RESULTS / g / f"S1_{c}_{depth}.csv")
                for c, g in (("mpcc", "main_mpcc"), ("ppo", f"main_ppo_{depth}"), ("ppo_safe", f"main_ppo_{depth}"),
                             ("ppo_safetrained", f"main_ppo_{depth}"))]
        runs = [(c, p) for c, p in runs if p.is_file()]
        if not runs:
            continue
        fig, axes = plt.subplots(5, 2, figsize=(11, 12), sharex=True)
        for c, p in runs:
            d = pd.read_csv(p).join(pd.read_csv(p.with_name(p.stem + "_post.csv"))[["contour_mm", "sdf_depth_mm", "body_depth_mm"]])
            for k, stroke in enumerate((1, 2)):
                g = d[d.stroke == stroke]
                axes[0, k].plot(g.progress, g.contour_mm, color=colors[c], label=c, lw=1)
                axes[1, k].plot(g.progress, g.sdf_depth_mm, color=colors[c], lw=1)
                axes[2, k].plot(g.progress, g.bevel_deg, color=colors[c], lw=1)
                axes[3, k].plot(g.progress, g.edge_yaw_deg, color=colors[c], lw=1)
                axes[4, k].plot(g.progress, g.lean_deg, color=colors[c], lw=1)
        spec = DEPTH_SPECS[depth]
        for k in range(2):
            axes[0, k].set_title(f"S1, Depth {depth}, stroke {k + 1}")
            axes[1, k].axhline(1000 * spec.band_high, color="red", ls="--", lw=0.8)
            axes[1, k].axhline(1000 * spec.band_low, color="gray", ls=":", lw=0.8)
            for r, lim in ((2, 10), (3, 10), (4, 30)):
                axes[r, k].axhline(lim, color="red", ls="--", lw=0.6)
                axes[r, k].axhline(-lim, color="red", ls="--", lw=0.6)
            axes[4, k].set_xlabel("progress s")
        for r, lab in enumerate(("contour err (mm)", "exact depth (mm)", "bevel (deg)", "edge yaw (deg)", "lean (deg)")):
            axes[r, 0].set_ylabel(lab)
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(fig_dir / f"s1_traces_depth{depth}.png", dpi=150)
        plt.close(fig)
    # compute-time histogram (S5 runs if present, else main S1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, pattern in (("mpcc", "S5_mpcc_*.csv"), ("ppo", "S5_ppo_[AB].csv"), ("ppo_safe", "S5_ppo_safe_*.csv")):
        vals = []
        for p in (RESULTS / "s5").glob(pattern):
            if p.stem.endswith(("_episodes", "_post")):
                continue
            vals.append(pd.read_csv(p).compute_ms.dropna())
        if vals:
            v = pd.concat(vals)
            ax.hist(v, bins=60, alpha=0.6, color=colors[c], label=f"{c} (mean {v.mean():.2f} ms, p95 {v.quantile(.95):.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("compute per control step (ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "compute_hist.png", dpi=150)
    plt.close(fig)
    # S2 distributions
    s2 = df[df.scenario == "S2"]
    if len(s2):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, col, lab in zip(axes, ("rms_contour_mm", "max_sdf_depth_mm", "max_bevel"),
                                ("RMS contour error (mm)", "max exact tip depth (mm)", "max |bevel| (deg)")):
            labels, data = [], []
            for (c, depth), g in s2[s2.group.str.startswith("main")].groupby(["controller", "depth_spec"]):
                labels.append(f"{c}\n{depth}")
                data.append(g[col].dropna())
            if data:
                ax.boxplot(data, tick_labels=labels, showfliers=True)
            ax.set_ylabel(lab)
            ax.set_yscale("log" if col != "max_bevel" else "linear")
        fig.suptitle("S2 perturbed starts")
        fig.tight_layout()
        fig.savefig(fig_dir / "s2_boxplots.png", dpi=150)
        plt.close(fig)


def main():
    global RESULTS, SUMMARY
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--root", type=Path, default=RESULTS, help="results folder (default results/eval_v4)")
    args = p.parse_args()
    RESULTS = args.root.resolve()
    SUMMARY = RESULTS / "summary"
    groups = args.groups or sorted(d.name for d in RESULTS.iterdir() if d.is_dir() and d.name != "summary")
    runs = []
    for g in groups:
        for csv in sorted((RESULTS / g).glob("*.csv")):
            if csv.stem.endswith(("_episodes", "_post")) or not csv.with_suffix(".done").is_file():
                continue
            runs.append(csv)
    print(f"[analyze] {len(runs)} runs in {groups}", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        for k, out in enumerate(pool.map(post_process, [str(r) for r in runs])):
            if (k + 1) % 25 == 0:
                print(f"[analyze] post-processed {k + 1}/{len(runs)}", flush=True)
    df = pd.concat([episode_metrics(r) for r in runs], ignore_index=True)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    df.to_csv(SUMMARY / "episodes_all.csv", index=False, float_format="%.5f")
    main_df = df[df.group.str.startswith("main") | (df.group == "s5")]
    if len(main_df):
        t = summarize(main_df[main_df.group != "s5"], ["controller", "scenario", "depth_spec"])
        t.to_csv(SUMMARY / "table_main.csv", index=False, float_format="%.4f")
        to_markdown(t, SUMMARY / "table_main.md", "Main comparison (E7)")
    abl = df[df.group == "abl_mpcc"].copy()
    if len(abl):
        abl["ablation"] = abl.run.str.split("_").str[0]
        # baseline = the main MPCC runs on the same episodes: S1, S3 and the first ABL_S2_STARTS S2 starts
        base = df[(df.group == "main_mpcc") & (df.controller == "mpcc") & df.scenario.isin(["S1", "S2", "S3"])].copy()
        sid = pd.to_numeric(base.start_id, errors="coerce")
        base = base[(base.scenario != "S2") | (sid < ABL_S2_STARTS)]
        base["ablation"] = "base"
        abl = pd.concat([base, abl], ignore_index=True)
        t = summarize(abl, ["ablation", "depth_spec", "scenario"])
        t.to_csv(SUMMARY / "table_ablation.csv", index=False, float_format="%.4f")
        to_markdown(t, SUMMARY / "table_ablation.md", "MPCC ablations (E8)")
    abt = df[df.group == "abl_tissue"].copy()
    if len(abt):
        abt["ablation"] = abt.run.str.split("_").str[0]
        # baseline = the main runs of the same controllers (tissue 1.0, MPCC with feed-forward) on the same episodes
        base = df[df.group.str.startswith("main") & df.controller.isin(abt.controller.unique())
                  & df.scenario.isin(["S1", "S2", "S3"])].copy()
        sid = pd.to_numeric(base.start_id, errors="coerce")
        base = base[(base.scenario != "S2") | (sid < ABL_S2_STARTS)]
        base["ablation"] = "f10"
        abt = pd.concat([base, abt], ignore_index=True)
        t = summarize(abt, ["depth_spec", "controller", "ablation", "scenario"])
        t.to_csv(SUMMARY / "table_tissue.csv", index=False, float_format="%.4f")
        to_markdown(t, SUMMARY / "table_tissue.md", "Tissue ablations: factor 0.5 / 1.0 / 1.5, off, MPCC without feed-forward")
    uns = df[df.group == "unseen_s2"]
    if len(uns):
        # S2 perturbed starts on the unseen shape mix_c, next to S2 on the training path (main runs, same start ids)
        sid = pd.to_numeric(df.start_id, errors="coerce")
        n_uns = int(pd.to_numeric(uns.start_id, errors="coerce").max()) + 1
        ref = df[df.group.str.startswith("main") & (df.scenario == "S2") & (sid < n_uns)]
        t = summarize(pd.concat([ref, uns], ignore_index=True), ["depth_spec", "controller", "shape"])
        t.to_csv(SUMMARY / "table_unseen.csv", index=False, float_format="%.4f")
        to_markdown(t, SUMMARY / "table_unseen.md", "S2 perturbed starts: training path vs unseen shape mix_c")
    s5 = df[df.group == "s5"]
    if len(s5):
        t = summarize(s5, ["controller", "depth_spec"])
        t.to_csv(SUMMARY / "table_s5.csv", index=False, float_format="%.4f")
        to_markdown(t, SUMMARY / "table_s5.md", "S5 compute (quiet machine)")
    figures(df, groups)
    print(f"[analyze] {len(df)} episodes -> {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
