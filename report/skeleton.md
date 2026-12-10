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
- Two-stroke stage A (`IsaacContrib-Incision-StageA-TwoStroke-SO101`, placed hand, 2 mm above the skin, 3 mm/s moving reference). All runs use 2,048 envs and take about 25 min on an RTX 5090.
  - One contour, 3,000 iterations: 91 % of strokes completed, mean |bevel| 3.4°.
  - The single-contour policy did not transfer. On two unseen variants (scaled, shifted) it completed 0 % of strokes, failing on bevel and edge yaw where the curve differs.
  - Ten training shapes, each with its own planned hand placement, 6,000 iterations: 96 % in training. Ending episodes 3 mm off the path (it was 15 mm) exposed corner cutting on an unseen shape.
  - Final stage A: 16 shapes, 8,000 iterations. Each episode starts from a perturbed pose: tip up to 1–2 mm off the start point, blade up to 3° off in bevel and edge yaw. Training completion 88 %, worst bevel per episode 7.2°.
  - Reward-design lessons, in order:
    - tracking the nearest point lets the policy hover → track a moving reference instead;
    - uncapped progress makes it race → end the episode if it runs ahead;
    - a lenient finish rule lets it rush the end of each stroke → count a stroke as done only when the reference is within 0.5 mm of the end;
    - an action limit below the fastest wrist motion a stroke needs forces it to run ahead to pre-rotate → raise the action scale from 0.03 to 0.06 rad/step.
- Stage B (`IsaacContrib-Incision-StageB-SO101`): target on the skin, depth cap 0.0944 mm (same as the OC baseline). Fine-tuned from stage A; a curriculum lowers the target from 2 mm to 0 over about 4,200 iterations, 8,000 iterations total.
  - Training: 93 % of strokes completed, 96 % of steps within the cap, RMS path error 0.87 mm, worst bevel per episode 6.8°.
- Evaluation (`rl/summarize_eval.py`): 28 strokes per run; same start every time; no early termination, so failures are recorded.
  - Success means the stroke completed, the tip stayed within 3 mm of the path throughout, and it never exceeded the cap.
  - Depth is measured against the skin at the nearest path point and is only reported within 3 mm of the path.

  | Run | Success | RMS track err | Max track err (median) | Steps within cap | Steps in 0–0.0944 mm band | Max depth (near path) | Worst bevel |
  |---|---|---|---|---|---|---|---|
  | Training contour | 100 % | 0.61 mm | 2.76 mm | 100 % | 33.5 % | 0.062 mm | 8.1° |
  | Training contour + safety filter | 100 % | 0.60 mm | 2.76 mm | 100 % | 20.1 % | 0.015 mm | 8.2° |
  | Unseen shape (`mix_c`) | 0 % | 2.34 mm | 4.6 mm | 93.4 % | 50.9 % | 1.75 mm | 8.0° |
  | Unseen shape + safety filter | 0 % | 3.73 mm | 7.48 mm | 98.4 % | 48.9 % | 2.72 mm | 23.2° |

  - On the training contour, RL meets the depth cap on every step.
    - The safety filter (stage E) brings the max depth from 0.062 mm to 0.015 mm, close to the MR-MPCC peak of 0.0138 mm, at no cost in tracking or completion.
    - It changes about half of all actions, slightly, and adds 0.28 ms per step.
  - "Within the cap" includes the tip being just above the skin. With the target on the skin, the tip is actually in the band only 20–34 % of the time.
  - Unseen shape: every stroke drifts more than 3 mm off the path somewhere, so the strict success rate is 0 %. Without the eval's early-stop relaxation, the same policy finished about 55 % of strokes.
    - The filter does not help here: its tangent-plane skin model is wrong far from the path, so it only acts within 3 mm.
    - Generalization to new contours is the main weakness of the RL approach. An optimization-based controller plans for each contour directly.
  - Compute: the policy forward pass takes 0.012 ms on the CPU (99th percentile 0.018 ms) and 0.040 ms on the GPU, batch 1. TODO: the OC pair's solve time per step for the comparison.
- Stage B band (`IsaacContrib-Incision-StageB-Band-SO101`): actually cutting. Fine-tuned from stage B for 5,000 iterations (16 min).
  - The target goes 0.047 mm into the skin, the middle of the 0–0.0944 mm band. A band reward pays 1 inside the band and falls off as exp(−gap / 0.05 mm) outside it. The stage-B penalty above the cap stays.
  - Training: 96 % of strokes completed, 92 % of steps in the band (stage B: about 33 %), 96 % within the cap, RMS path error 0.46 mm.
  - With the target inside the skin, the safety filter keeps the predicted depth halfway between the target depth and the cap (0.071 mm).

  | Run | Success | RMS track err | Max track err (median) | Steps within cap | Steps in band | Max depth (near path) | Worst bevel |
  |---|---|---|---|---|---|---|---|
  | Training contour | 42 % | 0.51 mm | 2.75 mm | 99.7 % | 99.7 % | 0.096 mm | 9.5° |
  | Training contour + safety filter | **100 %** | 0.47 mm | 2.67 mm | 100 % | 99.7 % | 0.071 mm | 9.5° |
  | Unseen shape (`mix_c`) | 54 % | 0.37 mm | 2.46 mm | 95.7 % | 92.2 % | 1.98 mm | 10.9° |
  | Unseen shape + safety filter | 54 % | 0.36 mm | 2.56 mm | 99.7 % | 95.9 % | 1.01 mm | 11.1° |

  - Training contour: the tip is in the cutting band on 99.7 % of steps (stage B: 33.5 %). Without the filter it exceeds the cap by at most 0.002 mm (0.096 mm), on 0.3 % of steps, which the strict success rule counts as a failure. The filter removes that: 100 % success, max 0.071 mm.
    - The filter now changes 67–77 % of the actions, by small amounts, at 0.29–0.30 ms per step. The policy works close to the filter's limit on purpose, so the filter is in use most of the time, not only as an emergency stop.
  - Unseen shape: the band model generalizes much better than stage B. Strict success rose from 0 % to 54 %, RMS tracking error fell from 2.34 to 0.36 mm, and steps in the band rose from 51 % to 92–96 %.
    - Every deep reading on `mix_c` comes from one place: the tip runs 2.6–4 mm past the end of stroke 1, where the skin at the nearest path point is the wrong reference for depth. None comes from the middle of a cut.
    - Fix in the generalization runs: a penalty for running past the end of the stroke, a ~15 mm lookahead with the heading ahead, and 41 training shapes (25 more random ones).
- Generalization attempt (`IsaacContrib-Incision-StageA-Gen-SO101` → `-StageB-Gen-` → `-StageB-Band-Gen-`): 41 training shapes (25 more random variants: scale 0.75–1.08, shift ±3 mm, rotation ±8°), lookahead extended from ~7 to ~15 mm plus the path heading ahead (observation 53 → 71 numbers), and a −2/mm penalty for running past the end of a stroke. Trained from scratch: 8,000 + 8,000 + 5,000 iterations (~70 min).
  - Training ended worse than the band model: 72 % completion (band model: 96 %), 80 % of steps in the band (92 %), RMS path error 1.17 mm (0.46 mm). 22 % of episodes ended for running ahead of the reference.
  - The new shapes are not harder: every shape needs 1.4–1.6°/step of joint motion at 3 mm/s, well under the 3.4°/step action limit. More likely the larger input and 2.5× more shapes needed more training than we gave it.

  | Run | Success | RMS track err | Max track err (median) | Steps within cap | Steps in band | Max depth (near path) | Worst bevel |
  |---|---|---|---|---|---|---|---|
  | Gen, training contour | 0 % | 1.12 mm | 1.83 mm | 99.3 % | 89.6 % | 0.160 mm | 9.9° |
  | Gen, unseen shape (`mix_c`) | 0 % | 0.92 mm | 1.53 mm | 88.0 % | 87.5 % | 0.225 mm | 22.2° |

  - The end-of-stroke penalty worked: the deepest point on `mix_c` fell from 1.0–2.0 mm to 0.225 mm, and the per-stroke worst path distance is the smallest of all models (1.5–1.8 mm).
  - Everything else got worse. The policy stalls (falls up to 8 mm behind the reference) and then lunges to catch up, and it briefly exceeds the cap once in every stroke, so strict success is 0 %. Its blade reaches 22° at the end of stroke 1 on `mix_c`.
  - Conclusion: the band model stays the main result. Better generalization needs longer training (or a curriculum over shapes), not just more shapes and a longer view.
- Stage B deep (`IsaacContrib-Incision-StageB-Deep-SO101`), for a separate comparison with the OC pair: a deeper cutting band of 0.5–1.5 mm, target 1.0 mm into the skin. Fine-tuned from the band model for 5,000 iterations on all 41 training shapes (the band model saw 16). A curriculum moves the target from 0.047 mm to 1.0 mm deep; the cap is 1.5 mm and the band reward's fall-off is 0.25 mm. The safety filter's limit is again halfway between target and cap (1.25 mm).
  - Training: 97 % of strokes completed, 99.6 % of steps in the band, 99.99 % within the cap, RMS path error 0.84 mm, 0.3 % of episodes ended for running ahead.

  | Run | Success | RMS track err | Max track err (median) | Steps within cap | Steps in 0.5–1.5 mm band | Max depth (near path) | Worst bevel |
  |---|---|---|---|---|---|---|---|
  | Training contour | **100 %** | 0.44 mm | 2.52 mm | 100 % | 97.8 % | 1.42 mm | 8.7° |
  | Training contour + safety filter | **100 %** | 0.50 mm | 2.52 mm | 100 % | 96.6 % | 1.18 mm | 8.7° |
  | Unseen shape (`mix_c`) | **100 %** | 0.46 mm | 2.77 mm | 100 % | 100 % | 1.36 mm | 9.6° |
  | Unseen shape + safety filter | **100 %** | 0.48 mm | 2.53 mm | 100 % | 98.6 % | 1.11 mm | 9.7° |

  - All four runs succeed on every stroke, including the unseen shape, with no filter needed. This is the first model that generalizes to `mix_c` under the strict rule; the band model's end-of-stroke overshoot is gone. The likely cause is training on 41 shapes with a good starting policy (fine-tuned rather than from scratch, unlike the generalization attempt).
  - The filter caps the max depth below its 1.25 mm limit (1.42 → 1.18 mm) and changes only ~18 % of actions (band model: 67–77 %), at 0.28 ms per step. It costs about 1 point of in-band time and 0.03–0.06 mm of RMS error, because it sometimes holds the tip slightly shallower than 0.5 mm.
  - Mean |bevel| on `mix_c` is higher (3.7° vs 2.3° on the training contour), still under 10° worst case.
  - Not done: stage C (resistance force, stiffness randomization). Stage D is partly covered by 16 hand placements and the perturbed starts.
- PPO ablation (LaTeX table in `report/ppo_ablation.tex`). Checkpoints that differ in one design choice, scored with the strict-success eval. Only the filter row is a clean ablation (same policy). The other rows are successive training stages, so the starting checkpoint changes too, and the 41-shape row also changes the depth band.

  | Change | Contour | Success | RMS track err | Steps in band | Max depth |
  |---|---|---|---|---|---|
  | Filter off → on, Depth A | training | 42 → 100 % | 0.51 → 0.47 mm | 99.7 → 99.7 % | 0.096 → 0.071 mm |
  | Filter off → on, Depth B | training | 100 → 100 % | 0.44 → 0.50 mm | 97.8 → 96.6 % | 1.42 → 1.18 mm |
  | Filter off → on, Depth B | unseen | 100 → 100 % | 0.46 → 0.48 mm | 100 → 98.6 % | 1.36 → 1.11 mm |
  | Band reward + target 0.047 mm deep (stage B → band) | training | 100 → 42 % | 0.61 → 0.51 mm | 33.5 → 99.7 % | 0.062 → 0.096 mm |
  | Band reward + target 0.047 mm deep (stage B → band) | unseen | 0 → 54 % | 2.34 → 0.37 mm | 50.9 → 92.2 % | 1.75 → 1.98 mm |
  | Training contours 1 → 16 → 41 | unseen | 0 (strokes completed, during training) → 54 → 100 % | – → 0.37 → 0.46 mm | – → 92.2 → 100 % | – → 1.98 → 1.36 mm |
  | Lookahead 7 → 15 mm + past-end penalty, 41 shapes, from scratch | training | 42 → 0 % | 0.51 → 1.12 mm | 99.7 → 89.6 % | 0.096 → 0.160 mm |
  | Lookahead 7 → 15 mm + past-end penalty, 41 shapes, from scratch | unseen | 54 → 0 % | 0.37 → 0.92 mm | 92.2 → 87.5 % | 1.98 → 0.225 mm |

  - The filter is the only free improvement. It turns Depth A on the training contour from 42 % to 100 % success, and it cuts the max depth by 16–18 % at Depth B. The cost is ≤ 0.06 mm of RMS, about 1 point of band time, and 0.28–0.30 ms per step.
  - The band reward turns tracking into cutting (33.5 → 99.7 % of steps in the band). Depth A success drops because the policy works right at the cap, which the filter fixes.
  - More training shapes give the largest gain on the unseen contour.
  - The longer lookahead with a past-end penalty removed the end-of-stroke overshoot. But trained from scratch with the same budget, the policy stalled mid-stroke.
  - Not measured: action scale 0.03 vs 0.06 (a design fix made during training), the blade and fine-tracking terms, and realistic actuators.

## 6. Conclusion [0.2 p]
- RL (PPO, Isaac Lab) traces the planned two-stroke incision on the trained contour with 100 % success: within the 0.0944 mm depth cap on every step, RMS tracking error 0.6 mm, |bevel| ≤ 8°. With a test-time safety filter, max depth falls to 0.015 mm, close to MR-MPCC's 0.0138 mm.
- Aiming 0.047 mm into the skin with a band reward, RL actually cuts: with the safety filter, the tip stays 0–0.0944 mm deep on 99.7 % of steps, with 100 % success and 0.47 mm RMS tracking error on the trained contour.
- A policy step costs about 0.01–0.04 ms.
- Weakness: unseen contours. Stage B: 0 % strict success and 2–4 mm RMS tracking error. The band model: 54 % success and 0.36 mm RMS; its remaining failures are overshooting the end of a stroke.
- A generalization attempt (41 shapes, 15 mm lookahead, end-of-stroke penalty) removed the end-of-stroke overshoot but, with the same training budget, tracked worse (0.9–1.2 mm RMS) and stalled mid-stroke.
- At 0.5–1.5 mm (target 1.0 mm), RL succeeds on 100 % of strokes on both the trained and the unseen contour: 98–100 % of steps in the band, never past the 1.5 mm cap, RMS tracking error 0.44–0.50 mm. Fine-tuning on 41 shapes fixed the unseen-shape failures.
- Next: longer training or a shape curriculum for generalization; stage C (tissue resistance).

## References [0.2 p]
- Schulman 2017 (PPO); Isaac Lab; ORBIT-Surgical; LapGym; MR-MPCC; one CMDP/Lagrangian paper; one CBF safety-filter paper; class readings.
