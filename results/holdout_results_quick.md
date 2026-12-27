# Holdout generalisation results (v0.5)

Train A only, 5000 steps, batch 64, seeds [0], greedy eval 20 episodes/split, zero-shot on B. No retraining on B (weights verified unchanged by evaluation).

| Agent | A train | B1 mild | B2 hard | B3 wide starts | B4 mirror | B1 retention |
|---|---:|---:|---:|---:|---:|---:|
| Linear Q | 9 ± 0 | 10 ± 0 | 12 ± 0 | 7 ± 0 | 9 ± 0 | 1.13 |
| DQN (MLP 128) | 228 ± 0 | 195 ± 0 | 171 ± 0 | 246 ± 0 | 236 ± 0 | 0.85 |
| GRM-H (stabilised) | 500 ± 0 | 500 ± 0 | 500 ± 0 | 449 ± 0 | 500 ± 0 | 1.00 |
| GRM-H no-context (ablation) | 500 ± 0 | 500 ± 0 | 500 ± 0 | 388 ± 0 | 500 ± 0 | 1.00 |
| GRM-H uniform replay (ablation) | 9 ± 0 | 10 ± 0 | 12 ± 0 | 7 ± 0 | 9 ± 0 | 1.13 |

Per-seed scores:

- Linear Q A_train: 9
- Linear Q B1_mild_physics: 10
- Linear Q B2_hard_physics: 12
- Linear Q B3_wide_starts: 7
- Linear Q B4_mirror: 9
- DQN (MLP 128) A_train: 228
- DQN (MLP 128) B1_mild_physics: 195
- DQN (MLP 128) B2_hard_physics: 171
- DQN (MLP 128) B3_wide_starts: 246
- DQN (MLP 128) B4_mirror: 236
- GRM-H (stabilised) A_train: 500
- GRM-H (stabilised) B1_mild_physics: 500
- GRM-H (stabilised) B2_hard_physics: 500
- GRM-H (stabilised) B3_wide_starts: 449
- GRM-H (stabilised) B4_mirror: 500
- GRM-H no-context (ablation) A_train: 500
- GRM-H no-context (ablation) B1_mild_physics: 500
- GRM-H no-context (ablation) B2_hard_physics: 500
- GRM-H no-context (ablation) B3_wide_starts: 388
- GRM-H no-context (ablation) B4_mirror: 500
- GRM-H uniform replay (ablation) A_train: 9
- GRM-H uniform replay (ablation) B1_mild_physics: 10
- GRM-H uniform replay (ablation) B2_hard_physics: 12
- GRM-H uniform replay (ablation) B3_wide_starts: 7
- GRM-H uniform replay (ablation) B4_mirror: 9
