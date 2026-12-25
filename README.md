<div align="center">

# GRM-H v0.1

### Partitioned HDC memory · GRM context · CTM refinement

**A small, from-scratch AI architecture experiment — memory and prediction
without a runtime LLM and without backpropagation in the core.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-14%20passing-brightgreen?style=for-the-badge)](#-run-it)
[![Status](https://img.shields.io/badge/Status-Research%20v0.1-orange?style=for-the-badge)](#-roadmap)
[![Author](https://img.shields.io/badge/Author-Prateek%20Rai-blueviolet?style=for-the-badge)](#-author)

![GRM-H results summary](results/charts/summary.png)

*One-page results summary. Charts show the weak points too — that is the point.*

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

> **Honest status:** this is early research code (v0.1), not a finished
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

![Memory recall vs stored items](results/charts/memory_recall_vs_n.png)

### Memory — noisy keys (fixed with top-5 partition search)

With 10% of key bits flipped, top-1 routing recall was
**0.588 / 0.437 / 0.392** at n = 100 / 500 / 1000. Diagnosis showed
the true partition often was not ranked first for a noisy key, so
recall now searches the top 5 partitions. Same keys and seeds:

| Stored items | Top-1 routing (before) | Top-5 search (after) |
|---:|---:|---:|
| 100 | 0.588 | **0.964** |
| 500 | 0.437 | **0.807** |
| 1000 | 0.392 | **0.729** |

Exact-key recall is unchanged. The cost is about 5x the cleanup
work per recall; `search_partitions=1` restores the old behaviour.

![Noisy-key recall](results/charts/memory_noisy_recall.png)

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

## Run it

Needs Python 3 and numpy (matplotlib for charts).

```bash
git clone https://github.com/pratieeek/grm-h-v0.git
cd grm-h-v0

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m unittest discover tests    # 14 tests
.venv/bin/python experiments/run_all.py        # memory + Pong experiments
.venv/bin/python experiments/make_charts.py    # regenerate charts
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
│   └── model.py           GRMH model class
├── tests/             unit + edge-case tests (14)
├── experiments/       memory, Pong, chart scripts
├── results/           measured outputs + charts/
├── output/            terminal output + screenshots
├── docs/              design notes
└── .vscode/           editor + run/debug configs
```

---

## Roadmap

- [x] **v0.1** — partitioned HDC memory, GRM context, CTM refinement, tests, charts
- [x] Noisy-key fix: top-5 partition search (0.392 -> 0.729 at n=1000)
- [ ] Adaptive partition search: expand only when best match is weak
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
