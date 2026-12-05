# Preliminary Report 2 — skeleton (RL pair)

Max 4 IEEE pages. Page budget in brackets. `TODO` = waiting on someone/something.

## 1. Introduction [0.4 p]
- Task: SO-101 arm (5 arm joints + gripper) holds a scalpel in simulation and makes a shallow incision along a closed contour on the back of a hand.
- Goal: compare a learned controller (PPO, RL pair) with an optimal-control baseline (MR-MPCC, OC pair) on the same task, same metrics.
- Why it is hard: millimetre-scale depth band on a curved surface, closed path (no natural end point), safety (never cut too deep).
- Scope: simulation only; simplified geometric depth/cutting model (no tissue mechanics yet).
- Contributions (planned): Isaac Lab environment for contour cutting; PPO policy with depth-band reward and curriculum; head-to-head evaluation vs MR-MPCC.
- TODO: reuse section 1 of Report 1 (claude.ai project) and tighten.

## 2. AI & Society [0.6 p]
- Positive: consistency/precision in repetitive surgical sub-tasks; training/simulation for surgeons; access in under-served areas.
- Negative: harm from errors (a learned policy has no formal guarantees, unlike constrained MPC); over-trust/automation bias; liability when an autonomous step fails.
- Issues: sim-to-real gap; validation and certification of learned controllers; data/bias if trained on narrow anatomy (one hand model here).
- Remedies: safety filters (CBFs) around the policy; human-in-the-loop supervision; transparent reporting of failure rates; domain randomization of anatomy (curriculum stage D).
- TODO: tie each point to the class readings (Caleb pasting list).

## 3. Related work [0.5 p]
- PPO (Schulman et al., 2017) — on-policy RL algorithm used here.
- Isaac Lab — GPU-parallel robot learning framework (thousands of envs).
- ORBIT-Surgical — surgical RL benchmark on Isaac Lab (closest platform match).
- LapGym / sofa_env — RL for soft-tissue / laparoscopic tasks.
- MR-MPCC (paper in repo `References/`) — model predictive contouring control, implemented by OC pair.
- Safe / constrained RL — CMDP & Lagrangian PPO; control-barrier-function safety filters (link to curriculum stage E).
- Class topics: MDPs, policy gradients / actor-critic, reward shaping, curriculum learning, safe RL vs. optimal control. TODO: Caleb's topic list.

## 4. Methodology [1.3 p]
### 4.1 Simulation setup
- Isaac Lab 3.0 + Isaac Sim 6.x (PhysX), SO-101 from `isaaclab_assets` (`SO101_CFG`).
- World frame = robot base, z up, metres; robot reaches toward −y.
- Tool tip: offset (−0.0022, −0.0007, −0.1498) m in gripper link frame (end of scalpel handle; no blade).
- Hand: `/World/HandFrame` pose chosen by the placement planner (§4.3): position (0.0345, −0.3627, 0.0774) m, yaw −90° / pitch 7° / roll −80° (hand on its side, resting on its lowest point). The original pose, (0, −0.210, 0.0299) m with no rotation, is kept for the legacy task. No collision or rigid body, so depth is computed geometrically.
### 4.2 Incision path
- `surface_path_drag_refit.json`: 164 anchors, closed, periodic cubic spline in progress s ∈ [0, 1).
- Lap length 91.6 mm; footprint 21.1 × 30.6 mm; z 31.4–39.7 mm in HandFrame. **Fig: `report_figures/incision_path.png`.**
- Dense 500-point world-frame copy for the env: `report_figures/contour_world_500.npy`.
### 4.3 Hand placement planner and the cut
- The cut is **two strokes, both from apex A to apex B**, one on each side of the closed contour. Requirements along each stroke:
  - the blade is square to the skin, with bevel ≤ 10°;
  - the edge leads, with edge yaw ≤ 10°;
  - the handle leans ≤ 30°.
- Blade metrics. With skin normal n, travel heading t (a 5 mm chord, because the drawn contour is jittery) and b = n × t:
  - bevel = asin(h·b);
  - lean = asin(h·t);
  - edge yaw = the angle of the edge e from t in the skin plane.
- **5-DoF limitation.** shoulder_lift, elbow_flex and wrist_flex are parallel, so the handle always lies in the vertical plane through the pan axis. With the tip fixed, only the in-plane pitch is free, plus wrist_roll. Holding the blade square along a curve therefore needs about 180° of wrist_roll per stroke, and bevel can only be kept small (≤ 8°), not zero. Where the hand sits decides whether the cut is feasible at all: the original pose gives a 42° bevel.
- The planner (`util/plan_placement.py`) searches over the hand pose instead: any rotation, anywhere on the table. Constraints:
  - the hand rests on the table or on a support ≤ 76.2 mm high;
  - a forearm capsule (r 30 mm, L 250 mm) and the hand stay clear of the robot along both strokes.
- Search stages: an orientation screen over 3,024 rotations, then a reach screen (closed-form planar IK), pointwise IK, and full-stroke continuation with task-priority IK (position first, orientation in the null space), then refinement. It takes about 2 min on one CPU core.
- Result for the current contour:

  | Metric | Value |
  |---|---|
  | Bevel max | 7.5° / 8.2° |
  | Bevel mean | 1.2° / 2.0° |
  | Lean max | 11° |
  | Edge yaw max | 0.2° |
  | Joint-limit margin | ≥ 18.6° |
  | Clearance: hand / forearm | 12.4 mm / 42.3 mm |

- Generality smoke test:
  - feasible on the contour scaled to 0.8 and on the contour shifted by 13 mm;
  - the contour rotated 45° fails only the joint-path continuity check (0.73 mm between samples against 0.25 mm), while its blade metrics pass. TODO.
- **Fig (TODO):** the planned hand pose with the two strokes, and bevel/lean along each stroke.
### 4.4 Depth model
- depth = −SDF(tip); exact mesh SDF exists (`util/hand_signed_distance.py`) but CPU/one point → precompute 3D grid over contour patch, trilinear lookup in torch.
- Depth band: TODO agree with OC pair — repo cap 0.0944 mm (one epidermis layer) vs our plan 0.5–1.5 mm.
### 4.5 MDP **(Fig: `report_figures/rl_loop.png`)**
- Action: Δ joint positions for 5 arm joints, gripper locked (alt: Cartesian tip deltas via differential IK).
- Observation: joint pos/vel; tip pos/vel in HandFrame; vectors to next 5 path points; surface normal; depth; progress; last action.
- Reward: + per newly completed segment; − lateral error; − (depth outside band)²; − over speed limit; − action jerk; + lap-completion bonus.
- Termination: depth past hard limit; tip leaves workspace; timeout.
- Reset: from `contour_drag_clearance_seed.csv` (joint angles vs s, clearance-checked) → episodes start on the contour at random s.
- Two-stroke stage A (`IsaacContrib-Incision-StageA-TwoStroke-SO101`). The legacy one-lap task is unchanged.
  - An episode is one stroke, A→B. Reset uses the planner's starting joints: tip on apex A, blade square, edge leading.
  - Observations add sin(bevel), sin(lean), sin and cos of the edge yaw, and the stroke id.
  - Rewards add −(bevel/10°)² and −(edge yaw/10°)², a +50 bonus for completing the stroke, and progress capped at a 3 mm/s target speed. That cap fixes the speed exploit seen in the one-lap run.
  - Episodes terminate if |bevel| > 15° or |edge yaw| > 45°.
### 4.6 Training
- PPO (RSL-RL), 1024–4096 headless envs. Template: `IsaacContrib-Keyboard-SO101` (manager-based env, same robot).
- Curriculum: A trace 2 mm above skin (no contact) → B depth band, one arc then full loop → C resistance force + stiffness randomization → D randomize hand pose & initial joints → E safety filter (compare with MPC).

## 5. Experiments and results [0.8 p]
- Pipeline check 1 — PPO on `IsaacContrib-Keyboard-SO101` (SO-101, sparse reward). **Fig: `report_figures/so101_keyboard_typing_reward.png`.**
  - Setup: 256 envs, 300 iterations (~18 min, ~2,700 env-steps/s) on an RTX 3080 12 GB. 4,096 envs ran out of GPU memory; 1,024 ran but at 34 s/iteration (memory spilling).
  - Result: mean reward stays ≈ 0 (−0.02 to 0.08). Underneath: key-press success 0 % at iter 100 → 2.6 % at iter 300; 54 % of episodes end on excessive contact; episode length peaks ~150 steps then falls to ~93 as the arm starts reaching the keys.
  - Lesson for our design: success-only reward → first successes only after ~250 iterations (task is tuned for 15,000) → motivates per-segment progress reward + dense depth/lateral shaping.
- Pipeline check 2 — PPO on `Isaac-Reach-Franka` (dense tip-tracking reward), 2,048 envs, 500 iterations, 8 min 51 s. **Fig: `report_figures/reach_franka_reward.png`.**
  - Mean reward −3.2 (iter ~15) → +0.26, plateau after ~300 iterations; tip position error 0.30 m → 0.05 m.
  - By the end 100 % of episodes terminate on success; episode length falls from ~360 to ~8 steps (target reached almost immediately).
  - Contrast with check 1: same PPO + framework, dense distance-based reward learns in minutes → supports dense shaping for stage A.
- Note: the keyboard task's own config says PhysX is "extremely slow" for it and trains on Newton/MJWarp; we used PhysX for both checks.
- OC baseline (MR-MPCC): 30 s lap completed; peak tip depth 0.0138 mm; full-scalpel depth check passed at all 1,801 steps. TODO: OC pair's figure + solve time.
- Stage A: implemented as `IsaacContrib-Incision-StageA-SO101` (`rl/so101_incision/`). **Fig: `report_figures/so101_incision_stage_a_reward.png`.**
  - Overnight run: 2,048 envs, 15,000 iterations (737 M env-steps), 2 h 41 min (~0.6 s/iteration, ~82 k steps/s).
  - Mean reward −0.2 → 135 and still rising at the end (not converged). From iteration ~100 on, every episode runs the full 10 s: 0 % off-path and 0 % below-skin terminations.
  - Tracking reward ≈ 0.83 throughout, i.e. mean distance to the 2 mm-lifted path ≈ 0.4 mm.
  - Progress reward 0.44 (iter 100) → 2.5 (1,000) → 3.0 (3,000) → 5.2 (7,000) → 14.3 (15,000). Converted to path indices this is ≥ 14 laps per 10 s episode at the end (≥ 130 mm/s) vs ~2.5 laps at iteration 1,000. Estimate from the logged reward, not yet checked in playback.
  - Caveat: the late reward growth comes from speed. Action-rate penalty grew from −0.007 to −1.56 → large, jerky actions. Progress is unbounded, so the policy learns to go as fast as possible. Fix for stage B: speed cap (reward progress only up to a target tip speed) and action clipping; then record a playback video.
  - Frame check: warm-start joints put the Isaac Lab tip 2.03 mm from the 2 mm-lifted path and −0.03 mm from the skin on average → robot base, joint zeros and tool-tip offset agree with the repo's model.
  - 30-iteration trial (512 envs, 17 s of training): mean reward −1.4 → +1.1; below-skin terminations 72 % → 9 %; episode length 13 → 483 / 500 steps. Policy first learned to hover, not progress → progress reward weight raised 0.2 → 1.0 for the overnight run.
- Evaluation protocol (shared with OC): log progress, tip tracking error, signed tip distance (mm), depth verdict, solve/inference time per step.
- Planned metrics: lap completion rate, RMS lateral error, % time in depth band, max depth, lap time, compute per step.

## 6. Conclusion [0.2 p]
- Environment, path and depth model are defined; MPC baseline runs a full lap; RL pipeline verified on keyboard task.
- Next: two-stroke stage A training on the planned placement, depth-band agreement, then stages B–E and head-to-head comparison.

## References [0.2 p]
- Schulman 2017 (PPO); Isaac Lab; ORBIT-Surgical; LapGym; MR-MPCC; one CMDP/Lagrangian paper; one CBF safety-filter paper; class readings.
