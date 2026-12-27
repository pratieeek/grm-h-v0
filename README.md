<div align="center">

# GRM-H v0.5

### Partitioned HDC memory · GRM context · CTM refinement

**A small, from-scratch AI architecture experiment — memory and prediction
without a runtime LLM and without backpropagation in the core.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-64%20passing-brightgreen?style=for-the-badge)](#-run-it)
[![Status](https://img.shields.io/badge/Status-Research%20v0.5-orange?style=for-the-badge)](#-roadmap)
[![Author](https://img.shields.io/badge/Author-Prateek%20Rai-blueviolet?style=for-the-badge)](#-author)

![GRM-H results summary](results/charts/summary.png)

*One-page results summary. Charts show the weak points too — that is the point.*

![v0.5 holdout generalisation, animated](results/charts/holdout.gif)

*Latest result (v0.5): train on standard CartPole, freeze, zero-shot
test on unseen physics/starts. Mild shift is retained, large shift
is not. Animated from the saved results — regenerate with
`experiments/make_gifs.py`.*

</div>

---

## Why this exists

Large models are powerful, but they are big, costly, and forget easily.
GRM-H explores a different direction:

| Problem | GRM-H idea |
|---|---|
| LLMs are large and expensive to run | A small memory-first architecture |
| Context is lost between sessions | Persistent partitioned memory |
| Training needs huge compute + backprop | Local learning rules in the core |
| World-model claims are hard to verify | Small, reproducible benchmarks first |

> **Honest status:** this is early research code (v0.5), not a finished
> model. Numbers below are measured, reproducible, and include the
> failures. Nothing here is claimed beyond what the experiments show.

---

## Architecture

```mermaid
flowchart LR
    A[Token / input] --> B[Representation map<br/>deterministic bipolar vector]
    B --> C[Partitioned HDC memory<br/>prototype routing · bind / bundle]
    B --> D[GRM context<br/>decaying state · Hebbian relations]
    C --> E[CTM refinement<br/>iterative cleanup · ablatable]
    D --> E
    E --> F[Recall / prediction]
```

| Component | File | What it does |
|---|---|---|
| Representation map | `src/grmh/representation.py` | Token name → fixed bipolar vector |
| Partitioned HDC memory | `src/grmh/memory.py` | Routes items to partitions, bind/bundle storage, overflow reported — never silently dropped |
| GRM context | `src/grmh/context.py` | Decaying context state + Hebbian relation matrix, no backprop |
| CTM refinement | `src/grmh/refine.py` | Simple iterative cleanup; set `refine_steps=0` to ablate |
| Model | `src/grmh/model.py` | `GRMH` class: `remember / recall`, `learn_sequence / predict_next` |
| Vector helpers | `src/grmh/vectors.py` | Bind, cosine, nearest-neighbour cleanup |

**Design rules**

- No LLM at runtime. No backpropagation in the core.
- Local learning only (Hebbian / state-table style updates).
- Every claim needs seeds, matched parameters/compute, and a strong baseline.
- Weak results are reported, not hidden.

---

## Results (measured, 5 seeds)

### Memory — exact-key recall

Partitioned memory stays near-perfect while a single bundle collapses.

| Stored items | Partitioned | Single bundle |
|---:|---:|---:|
| 100 | **1.000** | 0.774 |
| 500 | **1.000** | 0.063 |
| 1000 | **0.9998** | 0.018 |

![Memory recall vs stored items, animated](results/charts/memory_recall.gif)

![Memory recall vs stored items](results/charts/memory_recall_vs_n.png)

### Memory — noisy keys (adaptive search, v0.2 Step 1)

With 10% of key bits flipped, recall used to fail because the true
partition often was not ranked first. Top-5 search helped. v0.2 goes
further: adaptive search expands in rounds (1 → 3 → 5 → 10 → 20 …)
and stops as soon as a match is clean enough (threshold 0.15, picked
on separate validation seeds, not the test seeds).

| Stored items | Top-5 search (v0.1) | Adaptive search (v0.2) | Avg partitions searched |
|---:|---:|---:|---:|
| 100 | 0.964 | **1.000** | 2.32 |
| 500 | 0.807 | **0.998** | 5.04 |
| 1000 | 0.729 | **0.992** | 7.61 |

Exact-key recall is unchanged (1.000 / 1.000 / 0.9998) and easy
queries still stop after searching 1 partition. Honest cost: a
completely unknown key searches every partition before giving up.

![Noisy-key recall](results/charts/memory_noisy_recall.png)

![Adaptive search cost](results/charts/adaptive_search_cost.png)

Full report: [`docs/v0.2/06-report.md`](docs/v0.2/06-report.md)
· Planning docs: [`docs/v0.2/`](docs/v0.2/)

### Occluded Pong (simplified 1D)

Context tracking beats stateless by a lot, but does **not** beat simple
linear extrapolation yet. 1D motion is too easy — the next task needs
bounces while hidden.

| Hidden steps | Context | Linear baseline | Stateless |
|---:|---:|---:|---:|
| 3 | 0.883 | **0.957** | 0.462 |
| 6 | 0.838 | **0.901** | 0.281 |
| 10 | 0.838 | **0.844** | 0.193 |

![Occluded Pong hit rate](results/charts/pong_hit_rate.png)

Full tables: [`results/memory_results.md`](results/memory_results.md) ·
[`results/pong_results.md`](results/pong_results.md) ·
terminal output in [`output/`](output/)

---

### Lorenz dynamical system (v0.3 Step 1)

First temporal / world-model test beyond Pong: predicting a chaotic
Lorenz system at horizons 1 / 5 / 10 / 20 steps. HDC features
(sign of a random projection, dim 1024) with a ridge readout,
against persistence and linear ridge on the raw state.
Normalised RMSE, lower is better, 5 seeds, no observation noise.

| Horizon | Persistence | Linear | HDC |
|---:|---:|---:|---:|
| 1 | 0.077 | **0.063** | 0.250 |
| 5 | 0.378 | 0.314 | **0.282** |
| 10 | 0.717 | 0.587 | **0.364** |
| 20 | 1.200 | 0.870 | **0.447** |

Honest reading: HDC loses badly at horizon 1 — `sign()` throws
away magnitude. It wins from horizon 5 onward, where the
nonlinearity matters, and keeps winning with 0.05 observation
noise. This tests HDC features + a trained readout, **not** yet
the full Hebbian context/memory pipeline; leave-one-out variants
are the next step to separate those. Chaos also sets a hard
limit: a 1e-6 nudge grows to separation 33.6 by 20 s, so this is
partial prediction, not exact forecasting.

![Lorenz prediction](results/charts/lorenz.png)

Full report: [`docs/v0.3/03-report-step1.md`](docs/v0.3/03-report-step1.md)
· Planning: [`docs/v0.3/01-planning.md`](docs/v0.3/01-planning.md)

### Hardening (v0.3)

Fuzzing every public entry point with 76 junk inputs (NaN, inf,
wrong types/shapes, huge sizes) found silent wrong answers,
confusing crashes, and resource-exhaustion hangs. All are fixed:
bad input raises a clear `ValueError`, a rejected call never
poisons stored state, no output is NaN/inf, and size caps stop
hangs. Experiment results are unchanged. Test suite is now
**44 passing**, including a fixed-seed fuzz test.

Details: [`docs/v0.3/04-hardening.md`](docs/v0.3/04-hardening.md)

---

### CartPole RL baseline (v0.4)

First RL test: balance a pole, max score 500, matched budget of
50,000 env steps, batch 64, 5 seeds, greedy eval on held-out
episodes. GRM-H uses soft-bipolar (tanh) hypervectors, a context
block [hv | 0.25*hv_prev], and partitioned replay.

| Agent | Clean | Obs noise .10 | Action noise .20 | Params |
|---|---|---|---|---|
| Linear Q | 165 ± 178 | 123 ± 109 | 109 ± 90 | 10 |
| DQN (MLP 128) | 210 ± 155 | 79 ± 44 | 63 ± 44 | 17,410 |
| GRM-H context+memory | **391 ± 192** | **310 ± 153** | **182 ± 87** | 1,024 |
| GRM-H + adelic gating | 309 ± 231 | 224 ± 173 | 151 ± 108 | 1,024 |

Per-seed GRM-H: 500, 500, 452, 495, 9 — three solves, one
collapse. Stabilisation (proj_scale 1.5 → 1.0, double-Q,
learning-rate decay) fixed the collapsing seed: **490 ± 16**
over 5 seeds, worst seed 459, no collapse. That stabilised
agent is the one tested in v0.5 below. Adelic gating did not
help on continuous control.
Full report: [`docs/v0.4/03-report.md`](docs/v0.4/03-report.md)

![CartPole clean scores](output/v0.4/cartpole_clean.png)

---

### Holdout generalisation (v0.5)

Train on standard CartPole only, freeze, test zero-shot on
unseen physics and start states. GRM-H retains 0.96 on mild
physics shift (471 vs 490) and beats linear/DQN on every
holdout split, but retention falls to 0.47 on hard physics +
wide starts combined — generalisation is supported for mild
shift, not large shift. Partitioned replay helps transfer
(uniform replay is better on train, worse on every holdout).
Mirror symmetry passes by construction (bias-free odd
features), not by learning. Full report:
[`docs/v0.5/02-report.md`](docs/v0.5/02-report.md)

| Agent | A train | B1 mild | B2 hard | B3 wide starts | B4 mirror | B5 extreme | B6 hard + wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Q | 165 ± 178 | 153 ± 168 | 127 ± 131 | 127 ± 124 | 167 ± 180 | 80 ± 60 | 81 ± 59 |
| DQN (MLP 128) | 210 ± 155 | 189 ± 159 | 141 ± 150 | 177 ± 138 | 229 ± 163 | 27 ± 11 | 143 ± 155 |
| **GRM-H (stabilised)** | **490 ± 16** | **471 ± 35** | **447 ± 51** | **329 ± 38** | **490 ± 16** | **302 ± 72** | 232 ± 52 |
| GRM-H no-context (ablation) | 406 ± 154 | 402 ± 124 | 427 ± 63 | 284 ± 116 | 406 ± 154 | 340 ± 92 | **240 ± 62** |
| GRM-H uniform replay (ablation) | 494 ± 5 | 446 ± 10 | 393 ± 9 | 282 ± 22 | 494 ± 5 | 213 ± 19 | 163 ± 17 |

Mean ± std over 5 seeds, max 500, greedy eval, 20 episodes per
split, no retraining on B (verified by a weight-snapshot test).
Every split is solvable by a hand-tuned PD controller (500, or
450 on wide starts), so the failures are policy failures, not
impossible tasks. Per-seed scores:
[`results/holdout_results.md`](results/holdout_results.md)

![Holdout generalisation, animated](results/charts/holdout.gif)

![Holdout generalisation](results/charts/holdout.png)

**Honest limits of this result**

- CartPole physics shifts are a proxy for an unseen level: same
  observation/action space, same reward, smooth dynamics. This
  does not prove transfer to a new game.
- 5 seeds, wide std bars on the baselines — no significance claim.
  The DQN is a small numpy MLP at batch 64 (matched budget, not a
  tuned DQN) and only 1/5 of its seeds solved A.
- Mirror (B4) passes by construction, not by learning.
- Zero-shot only. Adaptation speed on B and training on a *range*
  of physics (domain randomisation) are the next experiments.

---

## Version comparison

I keep this table updated with every version, so anyone can see
what actually changed — and what did not. Same benchmarks, same
seeds, same setup (dim 1024, 5 seeds) unless a row says otherwise.

|  | v0.1 | v0.2 (Step 1) | v0.3 (Step 1 + hardening) | v0.4 (CartPole) | v0.5 (holdout) |
|---|---|---|---|---|
| Release | [v0.1](https://github.com/pratieeek/grm-h-v0/releases/tag/v0.1) | [v0.2](https://github.com/pratieeek/grm-h-v0/releases/tag/v0.2) | [v0.3](https://github.com/pratieeek/grm-h-v0/releases/tag/v0.3) | included in v0.5 | [v0.5](https://github.com/pratieeek/grm-h-v0/releases/tag/v0.5) |
| Branch | `dev` — untouched starting point | `main` | `main` | `main` | `main` |
| Memory search | Fixed top-5 partition search | Adaptive search: expands 1 → 3 → 5 → 10 → 20 … until the match is clean enough | Same adaptive search | same as v0.3 | same as v0.4 |
| Noisy-key recall, n=100 | 0.964 | **1.000** | **1.000** | same as v0.3 | same as v0.4 |
| Noisy-key recall, n=500 | 0.807 | **0.998** | **0.998** | same as v0.3 | same as v0.4 |
| Noisy-key recall, n=1000 | 0.729 | **0.992** | **0.992** | same as v0.3 | same as v0.4 |
| Exact-key recall (n=100 / 500 / 1000) | 1.000 / 1.000 / 0.9998 | 1.000 / 1.000 / 0.9998 | 1.000 / 1.000 / 0.9998 (unchanged) | same as v0.3 | same as v0.4 |
| Avg. partitions searched (noisy, n=1000) | 5 (fixed) | 7.61 (only expands when needed) | 7.61 | same as v0.3 | same as v0.4 |
| Occluded Pong (context, hidden 3 / 6 / 10) | 0.883 / 0.838 / 0.838 | Same, still below linear | Same, still below linear | same as v0.3 | same as v0.4 |
| Lorenz RMSE horizon 20 (lower better) | — | — | **HDC 0.447** vs linear 0.870, persistence 1.200 | same as v0.3 | same as v0.4 |
| Lorenz RMSE horizon 1 | — | — | HDC 0.250 vs **linear 0.063** (HDC loses short horizon) | same as v0.3 | same as v0.4 |
| Input hardening | Basic validation | Basic validation | Fuzz-proof: clear errors, no NaN, no state poisoning, size caps | same as v0.3 | same as v0.4 |
| Tests | 14 passing | 20 passing | 44 passing | **54 passing** | **64 passing** |
| Docs | README, design notes, charts | + v0.2 planning docs and report | + v0.3 planning, Lorenz report, hardening report | + v0.4 planning, CartPole report, errors log | + v0.5 planning, holdout report, errors log |
| Holdout B1 retention | — | — | — | — | **0.96** (B6 combo 0.47) |

Honest read: v0.2 fixed noisy memory (0.729 → 0.992 at n=1000).
v0.3 adds the first dynamical-system evidence — HDC prediction
wins at longer Lorenz horizons, loses at horizon 1 — and makes
the code hard to break. Pong still does not beat linear, and the
full context pipeline is not yet separated by ablation. Those
are the next steps, not something quietly solved.

---

## Run it

Needs Python 3 and numpy (matplotlib for charts).

```bash
git clone https://github.com/pratieeek/grm-h-v0.git
cd grm-h-v0

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m unittest discover tests    # 64 tests
.venv/bin/python experiments/run_all.py        # memory + Pong experiments
.venv/bin/python experiments/cartpole_test.py  # v0.4 CartPole baseline
.venv/bin/python experiments/holdout_test.py --quick  # v0.5 holdout smoke run
.venv/bin/python experiments/holdout_test.py   # v0.5 holdout, full (~25 min)
.venv/bin/python experiments/make_charts.py    # regenerate charts
.venv/bin/python experiments/make_gifs.py      # regenerate README GIFs from saved results
```

Results are written to `results/` as Markdown / CSV / JSON.
Charts only plot the saved numbers; error bars are std over 5 seeds.

> Use the project venv — if your system Python has no numpy, imports
> fail with `ModuleNotFoundError: No module named 'numpy'`.

---

## Project structure

```text
grm-h-v0/
├── src/grmh/          core code
│   ├── vectors.py         bipolar vector helpers
│   ├── representation.py  token -> vector map
│   ├── memory.py          partitioned HDC memory
│   ├── context.py         GRM context + Hebbian relations
│   ├── refine.py          CTM refinement
│   ├── cartpole.py        CartPole agents: GRM-H, DQN, Linear Q (v0.4/v0.5)
│   └── model.py           GRMH model class
├── tests/             unit + edge-case + hardening + CartPole + holdout tests (64)
├── experiments/       memory, Pong, Lorenz, CartPole, holdout, chart/GIF scripts
├── results/           measured outputs + charts/
├── output/            terminal output + screenshots
├── docs/              design notes
```

---

## Roadmap

- [x] **v0.1** — partitioned HDC memory, GRM context, CTM refinement, tests, charts
- [x] Noisy-key fix: top-5 partition search (0.392 -> 0.729 at n=1000)
- [x] **v0.2 Step 1** — adaptive partition search (noisy recall 0.729 -> 0.992 at n=1000)
- [x] **v0.3 Step 1** — Lorenz dynamical stability: HDC wins horizon >=5, loses horizon 1
- [x] **v0.3 hardening** — fuzz-proof inputs, 44 tests, results unchanged
- [ ] 5 architecture variants, leave-one-out + accumulative
- [x] **v0.4** — CartPole RL baseline: GRM-H 391 ± 192, best mean, stabilised 490 ± 16
- [x] **v0.5** — holdout generalisation: mild shift retained (0.96), large shift not (0.47)
- [x] Stabilise collapsing seed (proj_scale 1.0 + double-Q + LR decay)
- [ ] Occluded CartPole, Acrobot/MountainCar, vision decision
- [ ] Action + observation noise in gym
- [ ] Harder Pong: bounces while hidden, real GRM context wired in
- [ ] Sequence task where context genuinely matters
- [ ] Matched-parameter / matched-compute ablations vs GRU + Transformer
- [ ] Frozen architecture definition + reproducible benchmark suite
- [ ] MVP demo, then publication decision based on evidence

---

## Author

**Prateek Rai** — design, code, experiments, and documentation.

## License

[MIT](LICENSE) © Prateek Rai
