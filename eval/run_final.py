"""Extra runs for the final report (results/eval_final), on top of the tissue-v4 matrix in results/eval_v4.

    C:/so101/tools-venv/Scripts/python.exe eval/run_final.py --groups ladder s4_sweep --workers 3
    C:/so101/tools-venv/Scripts/python.exe eval/run_final.py --list

Groups (same episode sets and runner as eval/run_matrix.py, so the cells line up with results/eval and
results/eval_v4):

* ladder: separates the two simulation changes made after the presentation (results/eval): the shared scalpel
  and the tissue force. Same 36 episodes per cell as the tissue ablation (S1, S3, S2 starts 0-15 per stroke):
  - mpcc, shared scalpel, tissue off: the tissue ablation's "off" cell re-run on this machine (machine check);
  - the presentation's PPO policies, shared scalpel, tissue off, without and with the filter: the scalpel alone;
  - the presentation's PPO policies (band / deep, trained without tissue force), shared scalpel, tissue 1.0x,
    without and with the test-time safety filter: what the force does to a policy that never felt it.
  The other cells are existing runs: results/eval (scene scalpel, no force: the presentation) and
  results/eval_v4 (abl_tissue, main).
* s4_sweep: S4 (hand motion mid-stroke) over 16 profiles, eval/profiles/s4_sweep/*.json: the E6 motion
  (1.5, -1.5, 0.5) mm + 2 deg about world z over 1 s, scaled by 0.5 / 1 / 2 / 4, starting 3 / 6 / 9 / 12 s
  into the stroke. One runner process per controller and depth runs all 16 profiles for both strokes
  (32 episodes; start id = profile name). Controllers: mpcc_track, ppo, ppo_safetrained (plain MPCC aborts by
  design whenever the hand moves).
* s1_traces: S1 for mpcc, ppo and ppo_safetrained at both depths, re-run here for the per-step traces in the
  report (results/eval_v4 keeps only the per-episode files).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import run_matrix  # noqa: E402

CK = REPO / "rl" / "checkpoints" / "v3_realistic"
POLICY = {"A": CK / "band_tissue_v4" / "policy.pt", "B": CK / "deep_tissue_v4" / "policy.pt"}
POLICY_SAFE = {"A": CK / "band_tissue_v4_safe" / "policy.pt", "B": CK / "deep_tissue_v4_safe" / "policy.pt"}
POLICY_OLD = {"A": CK / "band" / "policy.pt", "B": CK / "deep" / "policy.pt"}  # the presentation's policies
SWEEP = HERE / "profiles" / "s4_sweep"
SCALES = (0.5, 1.0, 2.0, 4.0)
ONSETS = (3.0, 6.0, 9.0, 12.0)


def write_sweep_profiles() -> list[Path]:
    base = json.loads((HERE / "profiles" / "s4_hand_motion.json").read_text(encoding="utf-8"))
    SWEEP.mkdir(parents=True, exist_ok=True)
    files = []
    for a in SCALES:
        for t0 in ONSETS:
            name = f"a{a:g}_t{t0:g}"
            prof = {"name": name,
                    "description": f"S4 sweep: the E6 motion scaled by {a:g}, starting {t0:g} s into the stroke",
                    "translation_m": [a * x for x in base["translation_m"]], "rotation_axis": base["rotation_axis"],
                    "rotation_deg": a * base["rotation_deg"], "onset_s": t0, "duration_s": base["duration_s"]}
            f = SWEEP / f"{name}.json"
            f.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
            files.append(f)
    return files


def jobs() -> list[tuple[str, str, list[str]]]:
    out = []

    def add(group, name, *args):
        out.append((group, name, [str(a) for a in args]))

    for depth in ("A", "B"):
        cells = {"off_mpcc": ["--controller", "mpcc", "--tissue", "off"],
                 "off_ppo-old": ["--controller", "ppo", "--policy", POLICY_OLD[depth], "--tissue", "off",
                                 "--controller-name", "ppo_old"],
                 "off_ppo-old-safe": ["--controller", "ppo", "--policy", POLICY_OLD[depth], "--safety", "--tissue",
                                      "off", "--controller-name", "ppo_old_safe"],
                 "f10_ppo-old":["--controller", "ppo", "--policy", POLICY_OLD[depth], "--controller-name", "ppo_old"],
                 "f10_ppo-old-safe": ["--controller", "ppo", "--policy", POLICY_OLD[depth], "--safety",
                                      "--controller-name", "ppo_old_safe"]}
        for tag, cargs in cells.items():
            base = [*cargs, "--depth", depth]
            add("ladder", f"{tag}_S1_{depth}", *base, "--scenario", "S1")
            add("ladder", f"{tag}_S3_{depth}", *base, "--scenario", "S3")
            add("ladder", f"{tag}_S2_{depth}", *base, "--scenario", "S2", "--starts", f"0:{run_matrix.ABL_S2_STARTS}")
    profiles = sorted(SWEEP.glob("*.json")) or write_sweep_profiles()
    for depth in ("A", "B"):
        ctrls = {"mpcc-track": ["--controller", "mpcc", "--mpcc-hand-motion", "track"],
                 "ppo": ["--controller", "ppo", "--policy", POLICY[depth]],
                 "ppo-safetrained": ["--controller", "ppo", "--policy", POLICY_SAFE[depth], "--safety",
                                     "--controller-name", "ppo_safetrained"]}
        for tag, cargs in ctrls.items():
            add("s4_sweep", f"S4sweep_{tag}_{depth}", *cargs, "--scenario", "S4", "--depth", depth,
                "--hand-motion", *profiles)
    # S1 again on this machine, for per-step traces (results/eval_v4 keeps only per-episode files)
    for depth in ("A", "B"):
        ctrls = {"mpcc": ["--controller", "mpcc"], "ppo": ["--controller", "ppo", "--policy", POLICY[depth]],
                 "ppo-safetrained": ["--controller", "ppo", "--policy", POLICY_SAFE[depth], "--safety",
                                     "--controller-name", "ppo_safetrained"]}
        for tag, cargs in ctrls.items():
            add("s1_traces", f"S1_{tag}_{depth}", *cargs, "--scenario", "S1", "--depth", depth)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="*", default=["ladder", "s4_sweep", "s1_traces"])
    p.add_argument("--only", nargs="*", default=None, help="job names (substring match)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    run_matrix.OUT = REPO / "results" / "eval_final"
    if not sorted(SWEEP.glob("*.json")):
        write_sweep_profiles()
    todo = [j for j in jobs() if j[0] in args.groups and (not args.only or any(o in j[1] for o in args.only))]
    if args.list:
        for g, n, a in todo:
            done = (run_matrix.OUT / g / f"{n}.done").is_file()
            print(f"{'done' if done else 'todo'}  {g}/{n}")
        return
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for name, status, secs in ex.map(lambda j: run_matrix.run_one(*j), todo):
            print(f"[final] {name}: {status} ({secs:.0f} s)", flush=True)
    print(f"[final] {len(todo)} jobs in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
