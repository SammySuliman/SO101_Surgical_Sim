"""Shared evaluation logger (E2): one per-step CSV and one per-episode CSV per run, for both controllers.

The first columns are exactly PPO's STAGE_A2_CSV columns (rl/so101_incision/mdp_two_stroke.py STEP_COLUMNS /
EPISODE_COLUMNS), so rl/summarize_eval.py reads these files unchanged; the E2 fields follow. One row per
20 ms tick (the tracker's tick, for both controllers), written after the physics steps of that tick.

Per step, besides PPO's columns: controller, scenario, depth spec, shape, stroke, start id; the tip in world
and HandFrame; the gripper orientation (world, wxyz) and the HandFrame pose, from which eval/analyze.py
recomputes the exact-SDF depth of the tip and of the whole scalpel (E4); q, q_dot and the joint targets
sent; lean; the controller's compute time this tick (solve / forward pass + filter; empty if it did not
compute); filter / fallback flags.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

STEP_COLUMNS = ["time_s", "env", "episode", "path", "progress", "ref_progress", "tracking_error_mm",
                "signed_tip_distance_mm", "depth_mm", "depth_ok", "in_band", "bevel_deg", "edge_yaw_deg", "lag_mm",
                "target_height_mm", "band_low_mm", "band_high_mm", "step_wall_ms"]
EXTRA_STEP = (["controller", "scenario", "depth_spec", "shape", "stroke", "start_id", "lean_deg", "ref_error_mm",
               "tip_x", "tip_y", "tip_z", "tip_hx", "tip_hy", "tip_hz", "grip_qw", "grip_qx", "grip_qy", "grip_qz",
               "hand_x", "hand_y", "hand_z", "hand_qw", "hand_qx", "hand_qy", "hand_qz"]
              + [f"q{j}" for j in range(5)] + [f"qd{j}" for j in range(5)] + [f"qcmd{j}" for j in range(5)]
              + ["compute_ms", "filter_active", "flags", "ctrl_progress",
                 # integration branch: which scalpel model, the tissue factor (0 = no tissue) and |F| on the tip
                 "scalpel", "tissue_factor", "tissue_force_n"])
EPISODE_COLUMNS = ["env", "episode", "path", "completed", "end_reason", "duration_s", "progress",
                   "rms_tracking_error_mm", "max_tracking_error_mm", "max_depth_mm", "pct_steps_within_cap",
                   "pct_steps_in_band", "mean_abs_bevel_deg", "max_abs_bevel_deg", "target_height_mm",
                   "band_low_mm", "band_high_mm"]
EXTRA_EPISODE = (["controller", "scenario", "depth_spec", "shape", "stroke", "start_id", "max_abs_lean_deg",
                  "max_abs_edge_yaw_deg", "max_lag_mm", "completion_time_s", "compute_ms_mean", "compute_ms_p95",
                  "compute_ms_max", "compute_count", "filter_steps", "fallback_count"]
                 + [f"peak_qd{j}" for j in range(5)] + ["wall_s", "notes", "scalpel", "tissue_factor",
                                                        "tissue_force_mean_n", "tissue_force_max_n"])


def _f(x, digits=4):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


class EvalLogger:
    def __init__(self, steps_path: Path, meta: dict):
        steps_path = Path(steps_path)
        steps_path.parent.mkdir(parents=True, exist_ok=True)
        self.steps_path = steps_path
        self.eps_path = steps_path.with_name(steps_path.stem + "_episodes.csv")
        self._files = [open(steps_path, "w", newline=""), open(self.eps_path, "w", newline="")]
        self.steps, self.eps = csv.writer(self._files[0]), csv.writer(self._files[1])
        self.steps.writerow(STEP_COLUMNS + EXTRA_STEP)
        self.eps.writerow(EPISODE_COLUMNS + EXTRA_EPISODE)
        self.meta = meta  # controller, scenario
        self.episode = 0

    def begin(self, tracker, start_id):
        self.episode += 1
        self.compute, self.qd_peak, self.filter_steps, self.fallbacks = [], np.zeros(5), 0, 0
        self.forces = []
        self.start_id = start_id

    def step(self, t, tracker, tip_w, tip_h, grip_quat, hand_pose, q, qd, qcmd, wall_ms, compute_ms=None,
             filter_active=False, flags="", ctrl_progress=None, force_n=None):
        p, spec = tracker.path, tracker.spec
        last = p.last
        depth = -1000 * tracker.height
        lo, hi = 1000 * spec.band_low, 1000 * spec.band_high
        hand_q = hand_pose[1]
        if compute_ms is not None:
            self.compute.append(compute_ms)
        self.qd_peak = np.maximum(self.qd_peak, np.abs(qd))
        self.filter_steps += int(bool(filter_active))
        self.fallbacks += int("fallback" in flags)
        if force_n is not None:
            self.forces.append(force_n)
        self.steps.writerow(
            [f"{t:.2f}", 0, self.episode, p.name, f"{tracker.idx / last:.4f}", f"{tracker.ref / last:.4f}",
             _f(1000 * tracker.dist), _f(1000 * tracker.height), _f(depth), int(depth <= hi), int(lo <= depth <= hi),
             f"{math.degrees(tracker.bevel):.2f}", f"{math.degrees(tracker.edge_yaw):.2f}",
             f"{(tracker.ref - tracker.idx) * 0.18:.2f}", _f(1000 * spec.lift), _f(lo), _f(hi), _f(wall_ms, 2),
             self.meta["controller"], self.meta["scenario"], spec.name, p.shape, p.stroke + 1, self.start_id,
             f"{math.degrees(tracker.lean):.2f}", _f(1000 * tracker.ref_dist)]
            + [f"{v:.7f}" for v in tip_w] + [f"{v:.7f}" for v in tip_h] + [f"{v:.7f}" for v in grip_quat]
            + [f"{v:.7f}" for v in hand_pose[0]] + [f"{v:.7f}" for v in hand_q]
            + [f"{v:.6f}" for v in q] + [f"{v:.5f}" for v in qd] + [f"{v:.6f}" for v in qcmd]
            + [_f(compute_ms, 3), int(bool(filter_active)), flags, _f(ctrl_progress, 5),
               self.meta.get("scalpel", ""), _f(self.meta.get("tissue_factor"), 3), _f(force_n, 5)])

    def end(self, tracker, reason, duration_s, completion_s, wall_s, notes=""):
        s, p, spec = tracker.stats, tracker.path, tracker.spec
        steps = max(1, s["steps"])
        c = np.asarray(self.compute, dtype=float)
        c = c[np.isfinite(c)]
        compute_summary = [_f(value, 3) for value in (c.mean(), np.percentile(c, 95), c.max())] if c.size else [""] * 3
        self.eps.writerow(
            [0, self.episode, p.name, int(reason == "stroke_done"), reason, f"{duration_s:.2f}",
             f"{(tracker.idx - tracker.start_idx) / p.last:.4f}", _f(math.sqrt(s["err_sq"] / steps)),
             _f(s["dist_max"]), _f(s["depth_max"]), f"{100 * s['in_cap'] / steps:.1f}",
             f"{100 * s['in_band'] / steps:.1f}", f"{s['bevel_sum'] / steps:.2f}", f"{s['bevel_max']:.2f}",
             _f(1000 * spec.lift), _f(1000 * spec.band_low), _f(1000 * spec.band_high),
             self.meta["controller"], self.meta["scenario"], spec.name, p.shape, p.stroke + 1, self.start_id,
             f"{s['lean_max']:.2f}", f"{s['yaw_max']:.2f}", f"{s['lag_max']:.2f}", _f(completion_s, 2),
             ] + compute_summary + [len(self.compute), self.filter_steps, self.fallbacks]
            + [f"{v:.4f}" for v in self.qd_peak] + [f"{wall_s:.2f}", notes]
            + [self.meta.get("scalpel", ""), _f(self.meta.get("tissue_factor"), 3),
               _f(float(np.mean(self.forces)) if self.forces else None, 5),
               _f(float(np.max(self.forces)) if self.forces else None, 5)])
        for f in self._files:
            f.flush()

    def close(self):
        for f in self._files:
            f.close()
