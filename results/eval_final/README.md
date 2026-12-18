# results/eval_final

Extra closed-loop runs for the final report, made with `eval/run_final.py` (Windows, Isaac Sim runner,
same episode sets as `eval/run_matrix.py`). They add to the tissue-v4 matrix in `results/eval_v4`.

| Folder | What it is |
|---|---|
| `ladder/` | Separates the two simulation changes since `results/eval`: shared scalpel without tissue (`off_*`: MPCC and the earlier PPO policies, with and without the filter) and the earlier PPO policies with tissue 1.0x (`f10_*`). 36 episodes per cell: S1, S3, S2 starts 0-15 per stroke. |
| `s4_sweep/` | S4 hand motion scaled 0.5 / 1 / 2 / 4 and started 3 / 6 / 9 / 12 s into the stroke (`eval/profiles/s4_sweep/*.json`), 32 episodes per controller and depth: tracking MPCC, PPO (`deep_tissue_v4` / `band_tissue_v4`) and PPO-FT (`*_v4_safe`). |
| `s1_traces/` | S1 re-run for MPCC, PPO and PPO-FT at both depths, for the per-step trace figure (step logs kept). |
| `check/` | Machine checks: MPCC with the scene vs the shared scalpel without tissue, and an S4-sweep smoke run. |
| `summary/episodes_all.csv` | All the above, post-processed with `eval/analyze.py` (written by the report's `make_assets.py`). |

Only per-episode files, run settings (`.json`), runner logs (`.txt`) and the summary are committed; other
per-step logs and `_post.csv` caches stay local, as in `results/eval_v4`.

Determinism: S1 here matches the Linux S1 in `results/eval_v4` to 0.005 mm; the MPCC shared-scalpel,
no-tissue cell gives 25 / 100 % strict (A / B) here vs 22.2 / 100 % in `results/eval_v4/abl_tissue`
(one episode differs).
