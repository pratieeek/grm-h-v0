# CartPole results (v0.4)

Budget: 50000 env steps/agent, 5 seeds, greedy eval on 20 held-out episodes (max 500). Noise evals are on the trained agent, no retraining.

| Agent | Clean | Obs noise .05 | Obs noise .10 | Action noise .10 | Action noise .20 | Trainable params |
|---|---|---|---|---|---|---|
| Linear Q | 59 ± 52 | 60 ± 50 | 57 ± 46 | 55 ± 46 | 44 ± 35 | 10 |
| DQN (MLP 128) | 419 ± 162 | 401 ± 171 | 286 ± 163 | 312 ± 180 | 134 ± 88 | 17410 |
| GRM-H context+memory | 184 ± 205 | 172 ± 181 | 152 ± 156 | 162 ± 173 | 101 ± 95 | 1024 |
| GRM-H + adelic gating | 283 ± 222 | 250 ± 191 | 218 ± 166 | 232 ± 178 | 137 ± 102 | 1024 |

Per-seed clean scores:

- Linear Q: 115, 128, 13, 30, 9
- DQN (MLP 128): 500, 500, 500, 94, 500
- GRM-H context+memory: 500, 28, 357, 9, 28
- GRM-H + adelic gating: 500, 23, 387, 9, 494
