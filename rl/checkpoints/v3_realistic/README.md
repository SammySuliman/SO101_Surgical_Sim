# PPO v3 checkpoints, realistic SO-101 (retrained from scratch, 2026-12-10)

| Folder | Stage | Task | Final checkpoint | Exported policy |
|---|---|---|---|---|
| `a/` | A (2 mm above the skin) | `IsaacContrib-Incision-StageA-TwoStroke-SO101` | `model_3500.pt` | `policy.pt`, `policy.onnx` |
| `b/` | B (lowered onto the skin) | `IsaacContrib-Incision-StageB-SO101` | `model_8199.pt` | – |
| `band/` | Band = **Depth A** policy (0–0.094 mm) | `IsaacContrib-Incision-StageB-Band-SO101` | `model_13198.pt` | `policy.pt`, `policy.onnx` |
| `deep/` | Deep = **Depth B** policy (0.5–1.5 mm) | `IsaacContrib-Incision-StageB-Deep-SO101` | `model_18197.pt` | `policy.pt`, `policy.onnx` |

`model_N.pt`: the RSL-RL checkpoint (actor, critic, observation normalizer, optimizer; N = cumulative PPO
iteration), usable with `isaaclab.exe play --checkpoint` or to continue training (`train_v3_realistic.ps1 -From`).
`policy.pt`: the TorchScript export (normalizer included) that `eval/sim_runner.py --controller ppo --policy` runs.
How each was trained: `results/ppo_training/README.md` and `chain.csv`.

Deep continues from Band's final checkpoint, so `model_18197.pt` has seen every stage (A 0–3,500, B 3,500–8,199,
Band 8,199–13,198, Deep 13,198–18,197). Isaac Lab check-evaluation of each: `results/ppo_training/p8_<stage>.csv`.
