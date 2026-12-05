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
- Hand: `/World/HandFrame` at (0, −0.210, 0.0299) m, no rotation; no collision/rigid body → depth computed geometrically.
### 4.2 Incision path
- `surface_path_drag_refit.json`: 164 anchors, closed, periodic cubic spline in progress s ∈ [0, 1).
- Lap length 91.6 mm; footprint 21.1 × 30.6 mm; z 31.4–39.7 mm in HandFrame. **Fig: `report_figures/incision_path.png`.**
- Dense 500-point world-frame copy for the env: `report_figures/contour_world_500.npy`.
### 4.3 Depth model
- depth = −SDF(tip); exact mesh SDF exists (`util/hand_signed_distance.py`) but CPU/one point → precompute 3D grid over contour patch, trilinear lookup in torch.
- Depth band: TODO agree with OC pair — repo cap 0.0944 mm (one epidermis layer) vs our plan 0.5–1.5 mm.
### 4.4 MDP **(Fig: `report_figures/rl_loop.png`)**
- Action: Δ joint positions for 5 arm joints, gripper locked (alt: Cartesian tip deltas via differential IK).
- Observation: joint pos/vel; tip pos/vel in HandFrame; vectors to next 5 path points; surface normal; depth; progress; last action.
- Reward: + per newly completed segment; − lateral error; − (depth outside band)²; − over speed limit; − action jerk; + lap-completion bonus.
- Termination: depth past hard limit; tip leaves workspace; timeout.
- Reset: from `contour_drag_clearance_seed.csv` (joint angles vs s, clearance-checked) → episodes start on the contour at random s.
### 4.5 Training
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
  - Progress reward 0.44 (iter 100) → 2.5 (1,000) → 3.0 (3,000) → 5.2 (7,000) → 14.3 (15,000). Playback of the final policy (2 episodes): 16.8 and 16.6 laps per 10 s episode (≈ 158 mm/s), vs ~2.5 laps at iteration 1,000 (estimated from the logged reward).
  - Caveat: the late reward growth comes from speed. Action-rate penalty grew from −0.007 to −1.56 → large, jerky actions. Progress is unbounded, so the policy learns to go as fast as possible. Fix for stage B: speed cap (reward progress only up to a target tip speed) and action clipping. **Video: `report_figures/videos/so101_incision_stage_a_play.mp4`.**
  - Frame check: warm-start joints put the Isaac Lab tip 2.03 mm from the 2 mm-lifted path and −0.03 mm from the skin on average → robot base, joint zeros and tool-tip offset agree with the repo's model.
  - 30-iteration trial (512 envs, 17 s of training): mean reward −1.4 → +1.1; below-skin terminations 72 % → 9 %; episode length 13 → 483 / 500 steps. Policy first learned to hover, not progress → progress reward weight raised 0.2 → 1.0 for the overnight run.
- Stage B: `IsaacContrib-Incision-StageB-SO101`. Target path 1 mm below the skin (band 0.5–1.5 mm), progress rewarded up to 7.5 mm/s, penalty above 11 mm/s, clipped actions, 15 s episodes.
  - First two runs (3,000 iterations each) plateaued at ~0.47× the target speed (0.6 laps per 15 s, ~3.6 mm/s). Cause: clipped actions × action scale 0.005 rad × PD gains (kp/kd = 5 /s) cap each joint at 0.025 rad/s (~4 mm/s at the tip). A reward change (speed smoothing, slack before the penalty) didn't help, which ruled out the reward.
  - Action scale 0.025: 0.97× target after 200 iterations. After 3,000 iterations (2,048 envs): progress 0.98, tip ~0.04 mm from the target path, inside the depth band, smooth actions (action-rate term −0.002 vs −1.56 in stage A), 0 % failures. Playback: 1.53 laps per 15 s ≈ 9.2 mm/s. **Video: `report_figures/videos/so101_incision_stage_b_play.mp4`.**
  - Lesson: check actuator/action limits before tuning rewards; a speed limit looks like a reward problem in the logs.
- Blade-direction feasibility (next stage, analysis only). Requirement: the blade's edge faces across the gripper fingers, and the tip moves only in that direction. Tip on the path + blade along the cut = 5 constraints for the 5 joints, so the wrist tilt is forced by the cut direction (the SO-101 wrist can't tilt sideways). At the current hand position the arm can do forced tilts of −4° to +42°; 54 of 100 sampled points need tilts outside that range. A shorter tool (blade at the jaw tips, 10.4 cm vs 15 cm from the wrist) reaches 84%. Options: shorter tool, moving/rotating the hand, or a soft constraint in RL; full loop in two strokes (the wrist roll covers 320°, not 360°). **Fig: `report_figures/blade_reach_diagram.png`.**
- Evaluation protocol (shared with OC): log progress, tip tracking error, signed tip distance (mm), depth verdict, solve/inference time per step.
- Planned metrics: lap completion rate, RMS lateral error, % time in depth band, max depth, lap time, compute per step.

## 6. Conclusion [0.2 p]
- Environment, path and depth model are defined; MPC baseline runs a full lap; RL pipeline verified on keyboard task.
- Stages A and B trained: the policy traces the loop 1 mm deep at ~9 mm/s with ~0.04 mm error.
- Next: blade-direction stage (decide tool length / hand placement), depth-band agreement, then stages C–E and head-to-head comparison.

## References [0.2 p]
- Schulman 2017 (PPO); Isaac Lab; ORBIT-Surgical; LapGym; MR-MPCC; one CMDP/Lagrangian paper; one CBF safety-filter paper; class readings.
