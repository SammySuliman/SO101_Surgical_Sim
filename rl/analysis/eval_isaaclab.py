"""P8/P9: evaluate a PPO checkpoint in Isaac Lab (the training simulator) for a fixed number of steps, and export it.

Same as ``isaaclab.exe play`` (play-mode config, RslRlVecEnvWrapper, the runner's inference policy, the
TorchScript/ONNX export to <run>/exported/), but headless, without the marker drawing, for a fixed number of
control steps, and with the evaluation switches as arguments instead of environment variables:

    C:/so101/IsaacLab/.venv/Scripts/python.exe rl/analysis/eval_isaaclab.py --task Band \
        --checkpoint <run>/model_4999.pt --num_envs 64 --steps 3000 --start-noise 0 [--safety] \
        --path rl/stage_a_path.npz --csv results/p8_isaaclab/band_s1.csv physics=isaacsim_physx

--task BandTissue / DeepTissue add the shared tissue force (--tissue-factor, default 1.0, fully on from step 0).

Writes the STAGE_A2_CSV step and episode files (rl/summarize_eval.py reads them) and copies the exported
policy to --export (optional). Only stroke completion or the 20 s time-out ends an episode (STAGE_A2_EVAL=1).
"""

import argparse
import contextlib
import os
import shutil
import sys
import time
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

ROOT = Path(__file__).resolve().parents[2]
TASKS = {"A": "IsaacContrib-Incision-StageA-TwoStroke-SO101", "B": "IsaacContrib-Incision-StageB-SO101",
         "Band": "IsaacContrib-Incision-StageB-Band-SO101", "Deep": "IsaacContrib-Incision-StageB-Deep-SO101",
         "BandTissue": "IsaacContrib-Incision-StageB-Band-Tissue-SO101",
         "DeepTissue": "IsaacContrib-Incision-StageB-Deep-Tissue-SO101"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000, help="control steps (50 Hz) to run")
    parser.add_argument("--start-noise", choices=("0", "1"), default="0")
    parser.add_argument("--safety", action="store_true")
    parser.add_argument("--tissue-factor", type=float, default=1.0,
                        help="*Tissue tasks: tissue strength multiplier, fully on from the first step (0 = no force)")
    parser.add_argument("--path", default=str(ROOT / "rl" / "stage_a_path.npz"))
    parser.add_argument("--csv", required=True)
    parser.add_argument("--export", default=None, help="copy exported/policy.pt (+ .onnx) to this folder")
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=[])
    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    os.environ.update(STAGE_A2_PATH=str(Path(args.path).resolve()), STAGE_A2_EVAL="1",
                      STAGE_A2_START_NOISE=args.start_noise, STAGE_A2_SAFETY="1" if args.safety else "0",
                      STAGE_A2_CSV=str(Path(args.csv).resolve()), STAGE_A2_ROBOT=os.environ.get("STAGE_A2_ROBOT", "realistic"),
                      STAGE_A2_TISSUE_FACTOR=str(args.tissue_factor))
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)

    import isaaclab_tasks  # noqa: F401
    from isaaclab.cli import load_external_tasks

    load_external_tasks()
    task = TASKS[args.task]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.events.draw = None  # marker drawing only (no physics)
    env_cfg.seed = args.seed
    args.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        try:  # Isaac Lab 3.1: the play command's runner helpers live in isaaclab_rl.entrypoints
            from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (configure_rsl_rl_env_cfg,
                                                                        create_rsl_rl_runner, wrap_rsl_rl_env)

            configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
            env = gym.make(task, cfg=env_cfg)
            cleanup.callback(env.close)
            env = wrap_rsl_rl_env(env, agent_cfg)
            runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
            runner.load(args.checkpoint, map_location=agent_cfg.device)
        except ImportError:  # Isaac Lab 3.0
            from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner,
                                            handle_deprecated_rsl_rl_cfg)

            agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())  # as the play command does
            env = gym.make(task, cfg=env_cfg)
            cleanup.callback(env.close)
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        export_dir = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "exported")
        runner.export_policy_to_jit(path=export_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_dir, filename="policy.onnx")
        if args.export:
            Path(args.export).mkdir(parents=True, exist_ok=True)
            for name in ("policy.pt", "policy.onnx"):
                shutil.copy2(os.path.join(export_dir, name), os.path.join(args.export, name))
        print(f"[eval] task {task}; checkpoint {args.checkpoint}; exported to {export_dir}; robot "
              f"{os.environ['STAGE_A2_ROBOT']}; action {type(env.unwrapped.action_manager.get_term('arm')).__name__}", flush=True)
        obs = env.get_observations()
        dump = int(os.environ.get("EVAL_DUMP", "0"))  # debug: print the first N observations/actions of every env
        t0 = time.perf_counter()
        with torch.inference_mode():
            for k in range(args.steps):
                action = policy(obs)
                if k < dump:
                    o = obs["policy"] if hasattr(obs, "keys") else obs
                    st = __import__("isaaclab_tasks.contrib.so101_incision.mdp_two_stroke", fromlist=["_st"])._st(env.unwrapped)
                    for e in range(env.num_envs):
                        print(f"[dump] step {k} env {e} stroke {int(st.stroke[e])} obs "
                              + " ".join(f"{v:.5f}" for v in o[e].tolist()) + " | act "
                              + " ".join(f"{v:.5f}" for v in action[e].tolist()), flush=True)
                obs, _, dones, _ = env.step(action)
                policy.reset(dones)
        print(f"[eval] {args.steps} steps x {args.num_envs} envs in {time.perf_counter() - t0:.1f} s -> {args.csv}", flush=True)


if __name__ == "__main__":
    main()
