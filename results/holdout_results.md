# Holdout generalisation results (v0.5)

Train A only, 50000 steps, batch 64, seeds [0, 1, 2, 3, 4], greedy eval 20 episodes/split, zero-shot on B. No retraining on B (weights verified unchanged by evaluation).

| Agent | A_train | B1_mild_physics | B2_hard_physics | B3_wide_starts | B4_mirror | B5_extreme_physics | B6_hard_plus_wide | B1 retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear Q | 165 ± 178 | 153 ± 168 | 127 ± 131 | 127 ± 124 | 167 ± 180 | 80 ± 60 | 81 ± 59 | 0.93 |
| DQN (MLP 128) | 210 ± 155 | 189 ± 159 | 141 ± 150 | 177 ± 138 | 229 ± 163 | 27 ± 11 | 143 ± 155 | 0.90 |
| GRM-H (stabilised) | 490 ± 16 | 471 ± 35 | 447 ± 51 | 329 ± 38 | 490 ± 16 | 302 ± 72 | 232 ± 52 | 0.96 |
| GRM-H no-context (ablation) | 406 ± 154 | 402 ± 124 | 427 ± 63 | 284 ± 116 | 406 ± 154 | 340 ± 92 | 240 ± 62 | 0.99 |
| GRM-H uniform replay (ablation) | 494 ± 5 | 446 ± 10 | 393 ± 9 | 282 ± 22 | 494 ± 5 | 213 ± 19 | 163 ± 17 | 0.90 |

Per-seed scores:

- Linear Q A_train: 135, 9, 9, 177, 495
- Linear Q B1_mild_physics: 116, 11, 11, 161, 467
- Linear Q B2_hard_physics: 99, 12, 12, 145, 368
- Linear Q B3_wide_starts: 119, 8, 9, 155, 346
- Linear Q B4_mirror: 139, 9, 9, 178, 500
- Linear Q B5_extreme_physics: 78, 20, 19, 102, 180
- Linear Q B6_hard_plus_wide: 102, 11, 12, 127, 155
- DQN (MLP 128) A_train: 88, 241, 106, 500, 115
- DQN (MLP 128) B1_mild_physics: 72, 167, 101, 500, 105
- DQN (MLP 128) B2_hard_physics: 28, 67, 78, 438, 96
- DQN (MLP 128) B3_wide_starts: 78, 142, 112, 450, 103
- DQN (MLP 128) B4_mirror: 89, 336, 106, 500, 115
- DQN (MLP 128) B5_extreme_physics: 21, 21, 48, 22, 21
- DQN (MLP 128) B6_hard_plus_wide: 23, 66, 89, 450, 86
- GRM-H (stabilised) A_train: 491, 459, 500, 500, 500
- GRM-H (stabilised) B1_mild_physics: 428, 429, 498, 500, 500
- GRM-H (stabilised) B2_hard_physics: 368, 404, 474, 487, 500
- GRM-H (stabilised) B3_wide_starts: 281, 286, 347, 352, 378
- GRM-H (stabilised) B4_mirror: 491, 459, 500, 500, 500
- GRM-H (stabilised) B5_extreme_physics: 184, 276, 326, 324, 402
- GRM-H (stabilised) B6_hard_plus_wide: 139, 221, 247, 257, 296
- GRM-H no-context (ablation) A_train: 500, 426, 500, 500, 103
- GRM-H no-context (ablation) B1_mild_physics: 452, 388, 500, 500, 168
- GRM-H no-context (ablation) B2_hard_physics: 408, 331, 492, 500, 404
- GRM-H no-context (ablation) B3_wide_starts: 320, 270, 363, 399, 70
- GRM-H no-context (ablation) B4_mirror: 500, 426, 500, 500, 103
- GRM-H no-context (ablation) B5_extreme_physics: 230, 233, 370, 428, 440
- GRM-H no-context (ablation) B6_hard_plus_wide: 152, 185, 277, 322, 262
- GRM-H uniform replay (ablation) A_train: 500, 489, 493, 489, 500
- GRM-H uniform replay (ablation) B1_mild_physics: 447, 436, 463, 438, 446
- GRM-H uniform replay (ablation) B2_hard_physics: 393, 386, 408, 383, 396
- GRM-H uniform replay (ablation) B3_wide_starts: 298, 257, 295, 254, 305
- GRM-H uniform replay (ablation) B4_mirror: 500, 489, 493, 489, 500
- GRM-H uniform replay (ablation) B5_extreme_physics: 205, 213, 249, 195, 205
- GRM-H uniform replay (ablation) B6_hard_plus_wide: 147, 157, 195, 154, 160
