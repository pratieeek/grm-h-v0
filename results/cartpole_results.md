# CartPole results (v0.4)

Budget: 50000 env steps/agent, 5 seeds, greedy eval on 20 held-out episodes (max 500). Noise evals are on the trained agent, no retraining.

| Agent | Clean | Obs noise .05 | Obs noise .10 | Action noise .10 | Action noise .20 | Trainable params |
|---|---|---|---|---|---|---|
| Linear Q | 165 ± 178 | 129 ± 118 | 123 ± 109 | 142 ± 139 | 109 ± 90 | 10 |
| DQN (MLP 128) | 210 ± 155 | 164 ± 156 | 79 ± 44 | 132 ± 110 | 63 ± 44 | 17410 |
| GRM-H context+memory | 391 ± 192 | 358 ± 176 | 310 ± 153 | 321 ± 156 | 182 ± 87 | 1024 |
| GRM-H + adelic gating | 309 ± 231 | 255 ± 195 | 224 ± 173 | 244 ± 181 | 151 ± 108 | 1024 |

Per-seed clean scores:

- Linear Q: 135, 9, 9, 177, 495
- DQN (MLP 128): 88, 241, 106, 500, 115
- GRM-H context+memory: 500, 500, 452, 495, 9
- GRM-H + adelic gating: 500, 500, 492, 45, 9
