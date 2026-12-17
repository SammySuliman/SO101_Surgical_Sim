"""E7/E8: run the evaluation matrix with eval/sim_runner.py, a few processes at a time, resumable.

    python eval/run_matrix.py --groups main_mpcc abl_mpcc --workers 2
    python eval/run_matrix.py --groups main_ppo_A --workers 2 --policy-A rl/checkpoints/v3_realistic/band/policy.pt
    python eval/run_matrix.py --list            # show the jobs and which are done

Linux (Isaac Lab 3.1, run from ~/IsaacLab so the Isaac Sim python runs the jobs):
    uv run --extra isaacsim python ~/SO101_Surgical_Sim/eval/run_matrix.py --groups main_ppo_A --workers 2 \
        --policy-A <band policy.pt> --policy-A-safe <filter-trained band policy.pt>

Every job writes <root>/<group>/<name>.csv (+ _episodes.csv, .json run settings, .done marker; root
results/eval_v4 by default, the tissue v4 evaluation; results/eval holds the earlier runs without tissue force)
and its console output to C:/so101/eval_logs (Windows) or ~/eval_logs (Linux) /<group>/<name>.log (outside the
repo; the [runner] summary lines are also copied to <root>/<group>/<name>.txt). A job whose .done marker exists
is skipped. The jobs run with EVAL_PYTHON if set, else C:/so101/IsaacLab/.venv/Scripts/python.exe if it exists,
else the python running this script.

PPO comes in three variants: ppo (no filter), ppo_safe (the same policy with the safety filter added at test
time) and ppo_safetrained (the filter-trained policy, --policy-A-safe / --policy-B-safe, run with the filter).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "results" / "eval_v4"  # --root
_WIN = os.name == "nt"
LOGS = Path(os.environ.get("EVAL_LOGS", "C:/so101/eval_logs" if _WIN else Path.home() / "eval_logs"))
_WIN_PY = Path("C:/so101/IsaacLab/.venv/Scripts/python.exe")
ISAAC_PY = Path(os.environ.get("EVAL_PYTHON", _WIN_PY if _WIN_PY.is_file() else sys.executable))
S2_STARTS = 256  # per stroke (E7)
S2_CHUNK = 32  # starts per job, so a long S2 run can be stopped and resumed
ABL_S2_STARTS = 16  # per stroke, for ablations (E8 runs one change at a time on S1-S3)
UNSEEN_S2_STARTS = 64  # per stroke, S2 perturbed starts on the unseen shape mix_c (group unseen_s2)


def jobs(policies: dict) -> list[tuple[str, str, list[str]]]:
    """(group, name, runner args)."""
    out = []

    def add(group, name, *args):
        out.append((group, name, [str(a) for a in args]))

    # --- E7 main matrix: MPCC (nominal settings) -------------------------------------------------------------
    for depth in ("A", "B"):
        add("main_mpcc", f"S1_mpcc_{depth}", "--controller", "mpcc", "--scenario", "S1", "--depth", depth)
        add("main_mpcc", f"S3_mpcc_{depth}", "--controller", "mpcc", "--scenario", "S3", "--depth", depth)
        add("main_mpcc", f"S4_mpcc_{depth}", "--controller", "mpcc", "--scenario", "S4", "--depth", depth)
        add("main_mpcc", f"S4_mpcc-track_{depth}", "--controller", "mpcc", "--scenario", "S4", "--depth", depth,
            "--mpcc-hand-motion", "track")
        for a in range(0, S2_STARTS, S2_CHUNK):
            add("main_mpcc", f"S2_mpcc_{depth}_{a:03d}", "--controller", "mpcc", "--scenario", "S2", "--depth", depth,
                "--starts", f"{a}:{a + S2_CHUNK}")
    # --- E7 main matrix: PPO, with and without the safety filter ------------------------------------------------
    for depth in ("A", "B"):
        policy = policies.get(depth)
        if policy is None:
            continue
        for safe in ("", "_safe", "_safetrained"):
            pol = policies.get(depth + "_safe") if safe == "_safetrained" else policy
            if pol is None:
                continue
            extra = ["--controller", "ppo", "--policy", pol] + (["--safety"] if safe else [])
            if safe == "_safetrained":
                extra += ["--controller-name", "ppo_safetrained"]
            g = f"main_ppo_{depth}"
            add(g, f"S1_ppo{safe}_{depth}", *extra, "--scenario", "S1", "--depth", depth)
            add(g, f"S3_ppo{safe}_{depth}", *extra, "--scenario", "S3", "--depth", depth)
            add(g, f"S4_ppo{safe}_{depth}", *extra, "--scenario", "S4", "--depth", depth)
            add(g, f"S2_ppo{safe}_{depth}", *extra, "--scenario", "S2", "--depth", depth)
    # --- E8 MPCC ablations (one change at a time; S1, S3 and 16 S2 starts per stroke; both depths) -------------
    ablations = {
        "N2": ["--horizon", "2"], "N8": ["--horizon", "8"],
        "T005": ["--period", "0.05"], "T02": ["--period", "0.2"],
        "wl01": ["--w-lag", "0.1"], "wl2": ["--w-lag", "2.0"],
        "wq005": ["--w-posture", "0.05"], "wq1": ["--w-posture", "1.0"],
        "rate05": ["--qdot-max", "0.5"], "prog15": ["--rate-factor", "1.5"],
        "nodepth": ["--no-depth"], "noblade": ["--no-blade"],
        "int24": ["--mpcc-gravity", "integral", "--mpcc-ki", "2.4"],  # the original runner's sag correction
        "int05": ["--mpcc-gravity", "integral", "--mpcc-ki", "0.5"],
        "ff0": ["--mpcc-ki", "0"],
        "surfaceA": ["--depth-a-target", "surface"],  # open decision 4: MPCC Depth A on the skin
    }
    for tag, extra in ablations.items():
        for depth in ("A", "B"):
            if tag == "surfaceA" and depth == "B":
                continue
            base = ["--controller", "mpcc", "--depth", depth, *extra]
            add("abl_mpcc", f"{tag}_S1_{depth}", *base, "--scenario", "S1")
            add("abl_mpcc", f"{tag}_S3_{depth}", *base, "--scenario", "S3")
            add("abl_mpcc", f"{tag}_S2_{depth}", *base, "--scenario", "S2", "--starts", f"0:{ABL_S2_STARTS}")
    # --- tissue ablations (one change at a time; S1, S3 and 16 S2 starts per stroke; both depths) ---------------
    # factor 1.0 with the MPCC feed-forward is the main matrix; here: tissue 0.5x / 1.5x / off for every
    # controller, and MPCC without its tissue feed-forward
    for depth in ("A", "B"):
        ctrls = {"mpcc": ["--controller", "mpcc"]}
        if policies.get(depth):
            ctrls["ppo"] = ["--controller", "ppo", "--policy", policies[depth]]
            ctrls["ppo-safe"] = ctrls["ppo"] + ["--safety"]
        if policies.get(depth + "_safe"):
            ctrls["ppo-safetrained"] = ["--controller", "ppo", "--policy", policies[depth + "_safe"], "--safety",
                                        "--controller-name", "ppo_safetrained"]
        variants = [("f05", ["--tissue-factor", "0.5"]), ("f15", ["--tissue-factor", "1.5"]), ("off", ["--tissue", "off"])]
        for ctrl, cargs in ctrls.items():
            for tag, extra in variants + ([("noff", ["--mpcc-tissue", "none"])] if ctrl == "mpcc" else []):
                base = [*cargs, "--depth", depth, *extra]
                add("abl_tissue", f"{tag}_{ctrl}_S1_{depth}", *base, "--scenario", "S1")
                add("abl_tissue", f"{tag}_{ctrl}_S3_{depth}", *base, "--scenario", "S3")
                add("abl_tissue", f"{tag}_{ctrl}_S2_{depth}", *base, "--scenario", "S2", "--starts", f"0:{ABL_S2_STARTS}")
    # --- unseen shape with perturbed starts: S2 on mix_c (S3's shape), every controller, both depths ------------
    for depth in ("A", "B"):
        ctrls = {"mpcc": ["--controller", "mpcc"]}
        if policies.get(depth):
            ctrls["ppo"] = ["--controller", "ppo", "--policy", policies[depth]]
            ctrls["ppo_safe"] = ctrls["ppo"] + ["--safety"]
        if policies.get(depth + "_safe"):
            ctrls["ppo_safetrained"] = ["--controller", "ppo", "--policy", policies[depth + "_safe"], "--safety",
                                        "--controller-name", "ppo_safetrained"]
        for ctrl, cargs in ctrls.items():
            for a in range(0, UNSEEN_S2_STARTS, 32):
                add("unseen_s2", f"S2mixc_{ctrl}_{depth}_{a:03d}", *cargs, "--scenario", "S2", "--shape", "mix_c",
                    "--depth", depth, "--starts", f"{a}:{a + 32}")
    # --- S5 compute timing: quiet machine, S1 repeated, one process at a time -----------------------------------
    for depth in ("A", "B"):
        add("s5", f"S5_mpcc_{depth}", "--controller", "mpcc", "--scenario", "S1", "--depth", depth, "--repeats", "5")
        for d2, policy in policies.items():
            if d2 == depth:
                add("s5", f"S5_ppo_{depth}", "--controller", "ppo", "--policy", policy, "--scenario", "S1",
                    "--depth", depth, "--repeats", "5")
                add("s5", f"S5_ppo_safe_{depth}", "--controller", "ppo", "--policy", policy, "--safety",
                    "--scenario", "S1", "--depth", depth, "--repeats", "5")
        if policies.get(depth + "_safe"):
            add("s5", f"S5_ppo_safetrained_{depth}", "--controller", "ppo", "--policy", policies[depth + "_safe"],
                "--safety", "--controller-name", "ppo_safetrained", "--scenario", "S1", "--depth", depth, "--repeats", "5")
    return out


def run_one(group, name, args):
    out = OUT / group / f"{name}.csv"
    if out.with_suffix(".done").is_file():
        return name, "skipped", 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    log = LOGS / group / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        code = subprocess.call([str(ISAAC_PY), str(HERE / "sim_runner.py"), *args, "--out", str(out)], cwd=REPO,
                               stdout=f, stderr=subprocess.STDOUT, env=env)
    lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("[runner]")]
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    status = "ok" if code == 0 and out.with_suffix(".done").is_file() else f"FAILED (exit {code}, see {log})"
    return name, status, time.time() - t0


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="*", default=["main_mpcc"])
    p.add_argument("--only", nargs="*", default=None, help="job names (substring match)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--policy-A", default=None, help="exported PPO policy for Depth A (band model)")
    p.add_argument("--policy-B", default=None, help="exported PPO policy for Depth B (deep model)")
    p.add_argument("--policy-A-safe", default=None, help="filter-trained PPO policy for Depth A (ppo_safetrained)")
    p.add_argument("--policy-B-safe", default=None, help="filter-trained PPO policy for Depth B (ppo_safetrained)")
    p.add_argument("--root", type=Path, default=OUT, help="results folder (default results/eval_v4)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--affinity", default=None, help="hex CPU mask for the workers, e.g. FFFF0000 = 2nd CCD")
    args = p.parse_args()
    if args.affinity:  # children inherit the CPU set and the below-normal priority (keeps training responsive)
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        me = k32.GetCurrentProcess()
        if not (k32.SetProcessAffinityMask(me, int(args.affinity, 16)) and k32.SetPriorityClass(me, 0x4000)):
            print(f"[matrix] could not set affinity/priority: error {ctypes.get_last_error()}", flush=True)
    OUT = args.root.resolve()
    policies = {d: str(Path(v).expanduser().resolve()) for d, v in (("A", args.policy_A), ("B", args.policy_B),
                ("A_safe", args.policy_A_safe), ("B_safe", args.policy_B_safe)) if v}
    todo = [j for j in jobs(policies) if j[0] in args.groups or args.list]
    if args.only:
        todo = [j for j in todo if any(s in j[1] for s in args.only)]
    if args.list:
        for g, n, a in todo:
            done = (OUT / g / f"{n}.done").is_file()
            print(f"{'done' if done else '    '}  {g:10s} {n:28s} {' '.join(a)}")
        return
    print(f"[matrix] {len(todo)} jobs, {args.workers} workers, results in {OUT}, python {ISAAC_PY}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for name, status, secs in pool.map(lambda j: run_one(*j), todo):
            print(f"[matrix] {name}: {status} ({secs:.0f} s, {(time.time() - t0) / 60:.1f} min elapsed)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
