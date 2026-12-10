"""Joint response of the stage-A environment to a unit action, per joint (P1/P7 evidence).

Builds the two-stroke task for the robot and action interface selected by STAGE_A2_ROBOT, STAGE_A2_ACTION
and STAGE_A2_ACTION_SCALE, starts all envs at apex A of stroke 1 of rl/stage_a_path.npz (no start noise,
terminations off), and applies

    env 0: zero action;  env 1 + j: raw action +AMPLITUDE on arm joint j for HOLD steps, then zero.

The measured joint positions and position targets of every physics substep are written to a CSV, plus
the tip's distance from its start. From it, rl/analysis/action_probe_summary.py derives the joint change
per control step per unit action (the effective action gain) and the overshoot.

    isaaclab.exe python? -> run with the Isaac Lab venv python:
    C:/so101/IsaacLab/.venv/Scripts/python.exe rl/analysis/action_probe.py --out results/p7_action/x.csv \
        physics=isaacsim_physx
"""

import argparse
import contextlib
import csv
import os
import sys
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

TASK = "IsaacContrib-Incision-StageA-TwoStroke-SO101"
ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--hold", type=int, default=10, help="control steps with the action on")
    parser.add_argument("--steps", type=int, default=30, help="control steps in total")
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=[])
    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    os.environ.setdefault("STAGE_A2_PATH", str(ROOT / "rl" / "stage_a_path.npz"))

    import isaaclab_tasks  # noqa: F401
    from isaaclab.cli import load_external_tasks

    load_external_tasks()
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg.scene.num_envs = 6
    env_cfg.events.reset_at_stroke_start.params["start_noise"] = False
    for name in ("off_path", "below_skin", "bevel_exceeded", "edge_lost", "fell_behind", "ran_ahead"):
        setattr(env_cfg.terminations, name, None)  # as STAGE_A2_EVAL=1 does
    env_cfg.rewards.failed = None
    args.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(TASK, cfg=env_cfg)
        cleanup.callback(env.close)
        base = env.unwrapped
        from isaaclab_tasks.contrib.so101_incision import mdp_two_stroke as mdp

        st = mdp._st(base)
        st.n_strokes = 1  # the reset draws the stroke from [0, n_strokes): stroke 1 for every env
        env.reset()
        robot = base.scene["robot"]
        term = base.action_manager.get_term(base.action_manager.active_terms[0])
        ids = term._joint_ids
        rows, substep, control = [], [0], [0]
        tip0 = mdp.tip_pose(base)[0].clone()
        original_apply = term.apply_actions

        def logged_apply():
            q = robot.data.joint_pos.torch[:, ids].clone()  # state after the previous physics step
            original_apply()
            target = robot.data.joint_pos_target.torch[:, ids].clone()
            tip = mdp.tip_pose(base)[0]
            for e in range(base.num_envs):
                rows.append([control[0], substep[0], e, *q[e].tolist(), *target[e].tolist(),
                             1000 * float((tip[e] - tip0[e]).norm())])
            substep[0] += 1

        term.apply_actions = logged_apply
        n = term.action_dim
        for k in range(args.steps):
            a = torch.zeros(base.num_envs, n, device=base.device)
            if k < args.hold:
                for j in range(n):
                    a[1 + j, j] = args.amplitude
            control[0] = k
            with torch.inference_mode():
                env.step(a)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["control_step", "substep", "env", *(f"q{j}" for j in range(n)), *(f"target{j}" for j in range(n)),
                        "tip_moved_mm"])
            w.writerows(rows)
        print(f"[probe] robot={os.environ.get('STAGE_A2_ROBOT')} action={type(term).__name__} "
              f"scale={term.cfg.scale} decimation={base.cfg.decimation} dt={base.physics_dt} -> {out}")


if __name__ == "__main__":
    main()
