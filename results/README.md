# results/

Every run of `src/train_baseline.py` writes `baseline_RAND<tag>_training_log.json` (settings, validation MSE,
per-network epochs), `_predictions.npz` (per-network predictions, git-ignored because of its size) and, since
14 November 2026, the trained ensemble in `models/baseline_RAND<tag>.pt` (git-ignored). The per-target test
scores `_metrics.csv` were written by the training script until then; they are now written by
`src/evaluate.py --report <tag>`, from the saved predictions. Nothing is deleted: the documents in `analysis/`
cite these files, and the history of the choices is part of the study.

All runs use the RAND split (seed 42) of the paper's baseline subset, 3 networks unless stated otherwise.
"val. pred." says whether the `.npz` contains the validation predictions (added on 5 November 2026); only those
runs can be re-scored with new criteria (`src/evaluate.py`) without retraining.

| group | tags | what it is | val. pred. | status |
|---|---|---|---|---|
| first reproduction | *(no tag)* | paper architecture 3 × 256, 10 networks, 3 November | no | superseded by `_mlp3x256_k20` (same model, 20 networks); kept as the reproducibility check |
| search reference | `_ref` | 3 × 256, no regularisation | no | reference of the search ([model_selection.md](../analysis/model_selection.md) §2) |
| weight decay, round 1 | `_wd1e-5`, `_wd1e-4`, `_wd1e-3` | values too small to act (§2.1) | no | negative result, kept |
| dropout | `_do0.05`, `_do0.1`, `_do0.2` | dropout after each hidden layer (§2.2) | no | negative result, kept |
| weight decay, round 2 | `_wd1e-2`, `_wd5e-2`, `_wd1e-1`, `_wd5e-1` | right scale (§2.3) | no | |
| architecture | `_2x128` … `_8x256`, `_3x512` | depth and width (§2.4) | no | |
| depth + weight decay | `_5x256_wd1e-1`, `_5x256_wd2e-1`, `_6x256_wd1e-1`, `_6x256_wd2e-1` | §2.5; the 5 × 256 / 1e-1 and 6 × 256 / 2e-1 runs are also seed 0 of the noise study | no | |
| run-to-run noise | `_5x256_wd1e-1_s1` … `_s4`, `_6x256_wd2e-1_s1` … `_s4` | same settings, other network seeds (§3) | **yes** | |
| final models | `_mlp5x256_wd1e-1_k20`, `_mlp6x256_wd2e-1_k20`, `_mlp3x256_k20` | 20 networks each (§7); first named `_A_final`, `_B_final`, `_paper`. The reference and the paper reproduction were retrained on 14 November with their weights saved in `models/`: identical predictions (largest difference 0.0), so the old files were removed; `_B_final` was only renamed | **yes** | reference (A), comparison (B), paper reproduction |

Other files:

| file | written by | content |
|---|---|---|
| `uq_metrics_RAND_test.csv` | `src/uq_metrics.py` | uncertainty metrics per run, K and target (test set) |
| `uq_calibration_RAND_test.csv` | `src/uq_metrics.py` | calibration curves (observed vs expected coverage) |
| `rescore_decision_RAND_val.csv` | `src/evaluate.py` | decision criteria of every run with validation predictions |
