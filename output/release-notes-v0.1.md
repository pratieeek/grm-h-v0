# GRM-H v0.1

**Partitioned HDC memory · GRM context · CTM refinement**

A small, from-scratch AI architecture experiment exploring memory and prediction without a runtime LLM and without backpropagation in the core. This is the clean v0.1 starting point on the `dev` branch — the same code for everyone to inspect, run, and build on.

By **Prateek Rai**.

## What's included

- **Representation map** — deterministic token-to-bipolar-vector encoding
- **Partitioned HDC memory** — prototype routing with bind/bundle storage; overflow is reported, never silently dropped
- **GRM context** — decaying context state with Hebbian relation updates, no backprop
- **CTM refinement** — iterative cleanup step that can be ablated (`refine_steps=0`)
- **Tests** — 14 unit and edge-case tests, all passing
- **Experiments** — memory recall and occluded Pong benchmarks, 5 seeds, with charts

## Measured results

### Memory — exact-key recall

| Stored items | Partitioned | Single bundle |
|---:|---:|---:|
| 100 | **1.000** | 0.774 |
| 500 | **1.000** | 0.063 |
| 1000 | **0.9998** | 0.018 |

### Memory — noisy keys (10% of key bits flipped)

Top-5 partition search fixed the main routing failure:

| Stored items | Top-1 routing (before) | Top-5 search (after) |
|---:|---:|---:|
| 100 | 0.588 | **0.964** |
| 500 | 0.437 | **0.807** |
| 1000 | 0.392 | **0.729** |

Exact-key recall is unchanged; the cost is roughly 5x cleanup work per recall.

### Occluded Pong (simplified 1D)

| Hidden steps | Context | Linear baseline | Stateless |
|---:|---:|---:|---:|
| 3 | 0.883 | **0.957** | 0.462 |
| 6 | 0.838 | **0.901** | 0.281 |
| 10 | 0.838 | **0.844** | 0.193 |

## Honest limitations

- This is early research code (v0.1), not a finished model.
- Noisy-key recall still drops as load increases; adaptive partition search is next.
- Pong context tracking beats stateless by a lot but does **not** beat simple linear extrapolation yet — no temporal-advantage claim is made from this task.
- Matched-parameter / matched-compute ablations against GRU and Transformer baselines are still to come.

## Run it

```bash
git clone https://github.com/pratieeek/grm-h-v0.git
cd grm-h-v0
git checkout dev

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m unittest discover tests    # 14 tests
.venv/bin/python experiments/run_all.py        # memory + Pong experiments
.venv/bin/python experiments/make_charts.py    # regenerate charts
```

## Attached

`grm-h-v0.1-outputs.zip` — benchmark outputs and charts: summary chart, memory / noisy-recall / Pong charts, terminal output screenshot and text, and the full result tables (Markdown / CSV / JSON).

## Author

**Prateek Rai** — design, code, experiments, and documentation.

## License

MIT © Prateek Rai
