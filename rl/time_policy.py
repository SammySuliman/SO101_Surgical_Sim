"""Time the trained policy's forward pass (the RL counterpart of the MPC's solve time per step).

Isaac Lab's play command exports the policy it loads to <run>/exported/policy.pt (TorchScript). This
script times one observation -> action call, batch size 1, on the CPU and (if present) the GPU.

    python rl/time_policy.py                       # newest run under ~/IsaacLab/logs/rsl_rl/<experiment>/
    python rl/time_policy.py path/to/policy.pt
"""

import argparse
import glob
import os
import time

import torch

DEFAULT_LOGS = "~/IsaacLab/logs/rsl_rl/so101_incision_stage_a_two_stroke"


def newest_policy(logs: str) -> str:
    found = sorted(glob.glob(os.path.join(os.path.expanduser(logs), "*", "exported", "policy.pt")))
    if not found:
        raise SystemExit(f"no exported policy under {logs}/*/exported/; run the play command once first")
    return found[-1]


def obs_dim(policy) -> int:
    for _, p in policy.named_parameters():
        if p.dim() == 2:
            return p.shape[1]
    raise SystemExit("could not find the policy's input size")


def time_on(policy, device: str, dim: int, repeats: int) -> tuple[float, float]:
    policy = policy.to(device)
    x = torch.zeros(1, dim, device=device)
    with torch.inference_mode():
        for _ in range(50):  # warm-up
            policy(x)
        times = []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            policy(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - t0))
    times.sort()
    return sum(times) / len(times), times[int(0.99 * (len(times) - 1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", nargs="?", help="exported policy.pt (default: newest under --logs)")
    parser.add_argument("--logs", default=DEFAULT_LOGS)
    parser.add_argument("--repeats", type=int, default=2000)
    args = parser.parse_args()
    path = args.policy or newest_policy(args.logs)
    policy = torch.jit.load(path, map_location="cpu").eval()
    dim = obs_dim(policy)
    print(f"policy: {path} (observation size {dim})")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        mean, p99 = time_on(policy, device, dim, args.repeats)
        print(f"  {device}: mean {mean:.3f} ms, 99th percentile {p99:.3f} ms per step (batch 1)")


if __name__ == "__main__":
    main()
