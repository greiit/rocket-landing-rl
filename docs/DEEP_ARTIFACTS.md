# Participant B — organized deep RL artifacts

This migration reorganizes existing saved artifacts only. No training, no fabricated values, and no changes to the shared `configs/default.yaml` or Participant A's source/results. This is a manual, copy-ready overlay of the final uploaded archive (4). Keep the original archive and move the obsolete notebook output folders to a backup outside the Git checkout only after verifying the new folders. No automatic migration script is required.

| Algorithm | E1/E3 no-wind completed seeds | E4 moderate-wind completed seeds |
|---|---:|---:|
| DQN | 3/3 | 3/3 |
| PPO | 3/3 | 3/3 |

- `notebooks/06_dqn_fast_tuning.ipynb`, `07_ppo_fast_tuning.ipynb`: read-only review of tuning, selected runs and historical evaluations; optional shared evaluation and replay.
- `notebooks/08_ppo_robust_training.ipynb`, `09_dqn_robust_training.ipynb`: read-only E4 status and comparison, optional evaluation and replay. Original training notebooks and all intermediate results remain in the backup. These new review notebooks do not silently launch training.
- `results/pilot/deep/`: six completed screening runs, selection tables, earlier abandoned full tuning. Pilot models in `models/pilot/deep/`.
- `results/train/<run_id>/`: completed selected 1M runs only, with `config.yaml`, `meta.json`, canonical `episodes.csv`, canonical `validation.csv`, source metadata/validation and SB3 diagnostics.
- `models/<run_id>.zip`, `<run_id>_best.zip`: original final and best checkpoint bytes; `.json` sidecars identify checkpoint and seed. Model IDs follow `utils/io.py`. Source and SHA-256 are recorded.
- `results/eval/deep/legacy_60000_60099.csv`: format matches `EVAL_COLUMNS`, but uses the old evaluation seed range and notebook classifier. Best and final have distinct run IDs. Original per-algorithm raw tables remain under `results/eval/deep/<algo>/legacy_60000_60099/`. Historical `results/eval/dqn_best.csv` and `ppo_best.csv` are pre-tuning results, not the newly selected models. Do not append either to the common evaluation file without review.
- `results/figures/deep/`: original pilot, E1/E3 and historical demo figures; historical trajectory CSVs under `results/eval/deep/`. Figures retain original meaning.
- `docs/DEEP_RUN_INVENTORY.csv`: source-to-destination map and missing/duplicate status.
- `configs/deep_selected_1m.yaml`: separate reproduction config frozen to actual selected hyperparameters; does not alter the team's default 3M budget.

## Important protocol differences
The shared `configs/default.yaml` requests 3,000,000 steps for tabular runs and test seeds [10000, 10099]. Selected DQN/PPO runs requested 1,000,000 steps (PPO actual 1,000,448). Their historical test seeds are 60000–60099; the earlier notebook uses a world-coordinate landing-pad check instead of the shared normalized-coordinate check. Validation records retain original outcomes. No-wind and robust groups cannot be combined with the classical results as an equal-budget comparison without agreement. We did NOT change or append `results/eval/episodes.csv`.

Use `python -m tools.evaluate_deep_saved --algo dqn --train-wind both` and similarly `--algo ppo` only when ready for evaluation (no training). This uses the shared evaluator and 10000–10099, writes `results/eval/deep/shared_10000_10099.csv`, and skips missing models. `--best` additionally evaluates best checkpoints. `--baselines` optionally evaluates Random and Heuristic under the shared protocol. Only merge reviewed same-protocol results after agreeing on budget; the five learned algorithms must be compared at a matched requested budget, or explicitly presented as unequal-budget results.

## E4 and historical runs
Incomplete and duplicate E4 attempts are not independent additional seeds. If the base attempt is complete it is chosen, otherwise the first completed retry in lexical order; no selection by test score. The original attempts, including interrupted progress and old standalone experiments, are preserved in the external backup. Older original-configuration DQN moderate-wind logs exist but are not substitutes for selected Zoo-light DQN. Older standalone checkpoint ZIPs were absent in the uploaded snapshot. All 12 selected main training runs, however, are complete. No missing final model was fabricated. E4 now has all three distinct training seeds for each algorithm and each training wind. The canonical E4 file has 9,600 rows (4,800 per algorithm), including both final and best checkpoints. It matches the original aggregate tables and the cache fingerprints of the selected saved checkpoints. Original E4 tables are under `results/eval/deep/<algo>/E4_60000_60099/`; the figures and GIFs are under `results/figures/deep/<algo>/E4_existing*`. DQN retry files differ in archive bytes, so the base completed runs were chosen by fixed rule, not by evaluation performance; all attempts remain in the source archive.

## CSV contract / limitations
Columns exactly match `utils/io.py`. Original notebook per-episode elapsed seconds were not recorded, so `elapsed_seconds` is blank; PPO epsilon and deep bins are blank. Original validation CSVs retain the extra physics fields. Best checkpoint metadata refers to the best validation step. Existing raw evaluation groups are not rewritten as newly evaluated episodes. `HeuristicAgent` is a small adapter to the built-in Gymnasium heuristic; simulator smoke testing is needed locally. The active review notebooks can run without a simulator when optional evaluation/replay flags are false.



## Existing code
`algorithms/dqn.py`, `algorithms/ppo.py` and `algorithms/deep_trainer.py` are copied byte-for-byte from the final repository; these are the existing shared training implementations. `baselines/heuristic_agent.py` is an added adapter. The four new notebooks review the completed runs with updated paths. The full original training notebooks are preserved in the source archive; the review notebooks do not run training.

## Git
The repository ignores `models/*`, `results/train/*`, and `results/pilot/`; share these via separate archives/link rather than force-adding large files. Commit review notebooks, code, configs, docs and the relevant CSVs/figures according to team policy. Make changes in a separate branch, review `git status` and `git diff --stat`, then create a PR. Do not replace `.git` or overwrite a teammate's files.
