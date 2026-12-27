# CartPole stabilisation ablation (v0.4 follow-up)

GRM-H only, 50k steps, batch 64, seeds 0-4, greedy eval 20 episodes. v0.4 base seed 4 collapsed to 9.

| Variant | Clean | Worst seed | Solved /5 | Obs .10 | Act .20 |
|---|---|---|---|---|---|
| GRM-H v0.4 base | 391 ± 192 | 9 | 3 | 310 | 182 |
| + double-Q | 391 ± 192 | 9 | 3 | 310 | 182 |
| + lr decay | 398 ± 195 | 9 | 4 | 296 | 167 |
| + double-Q + lr decay | 398 ± 195 | 9 | 4 | 296 | 167 |

Per-seed clean scores:

- GRM-H v0.4 base: 500, 500, 452, 495, 9
- + double-Q: 500, 500, 452, 495, 9
- + lr decay: 500, 500, 481, 500, 9
- + double-Q + lr decay: 500, 500, 481, 500, 9
