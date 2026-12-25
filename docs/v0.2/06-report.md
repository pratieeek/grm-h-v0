# GRM-H v0.2 — Report

Author: Prateek Rai
Version: v0.2 (in progress — sections filled as steps finish)
Previous version: v0.1 (dev branch + release, untouched baseline)

> Fill this in step by step. Do not write conclusions before
> the numbers exist. Delete these instruction lines at the end.

## Summary

<!-- 5-8 lines: what v0.2 tried, what improved, what did not.
     Written last, after all results are in. -->

## Background

GRM-H is a small from-scratch architecture experiment:
representation map + partitioned HDC memory + GRM relational
context + CTM iterative refinement. No LLM at runtime, no
backpropagation in the core, local learning only.

v0.1 established the clean baseline. Exact-key memory recall
was 1.000 / 1.000 / 0.9998 at n = 100 / 500 / 1000 while a
single bundle collapsed (0.774 / 0.063 / 0.018). Two weak
points were measured honestly:

1. Noisy-key recall (10% bits flipped) reached only
   0.964 / 0.807 / 0.729 even after top-5 partition search.
2. On occluded Pong, context tracking (0.883 / 0.838 / 0.838)
   did not beat linear extrapolation (0.957 / 0.901 / 0.844).

v0.2 attacks both, step by step, with planning documents,
an errors log, and a testing plan written before the code.

## Method

<!-- One subsection per step. State the expectation written
     before coding, then what was actually built. -->

### Step 1 — Adaptive partition search (DONE 2026-12-25)
Expectation written before coding: noisy recall at n=1000
above 0.729 (ideally >0.90), average partitions searched
roughly 5-10 noisy / ~1 exact, exact recall unchanged.
Design: expand search in cumulative rounds 1, 3, 5, 10, 20,
... and stop when the best candidate match scores >= 0.15.
Threshold picked on validation seeds 100-104 (correct p1
0.151-0.169 vs wrong-partition p99 0.123-0.144 under noise),
never on test seeds 0-4. Fixed top-1/top-5 kept for ablation.
Cost measure: average partitions searched per query.

### Step 2 — Harder Pong (bounce while hidden)
<!-- Task design / baselines including bounce-aware analytic -->

### Step 3 — Sequence task
<!-- Generator design / why context is required / baselines -->

### Step 4 — Ablations
<!-- Which components removed, same seeds/settings -->

## Results

<!-- Tables + charts. Mean ± std, 5 seeds. Cost reported
     next to every gain. Charts from results/charts/. -->

### Memory
| n | Setting | Exact recall | Noisy recall | Avg partitions searched |
|---:|---|---:|---:|---:|
| 100 | top-5 (v0.1) | 1.000 | 0.964 | 5 |
| 500 | top-5 (v0.1) | 1.000 | 0.807 | 5 |
| 1000 | top-5 (v0.1) | 0.9998 | 0.729 | 5 |
| 100 | adaptive (v0.2) | 1.000 | 1.000 | 1 exact / 2.32 noisy |
| 500 | adaptive (v0.2) | 1.000 | 0.998 | 1 exact / 5.04 noisy |
| 1000 | adaptive (v0.2) | 0.9998 | 0.992 | 1.02 exact / 7.61 noisy |

Step 1 result: expectation met. Noisy recall at n=1000 rose
0.729 -> 0.992 (+-0.004) for 7.61 average partitions searched
(vs 5 fixed, vs 100 for searching everything); exact queries
now cost ~1 partition instead of 5. Tests 20/20. Charts:
results/charts/memory_noisy_recall.png and
adaptive_search_cost.png; outputs in output/step1-*.

### Harder Pong
| Hidden steps | Stateless | Linear | Bounce-aware | Context |
|---:|---:|---:|---:|---:|
| 3 | | | | |
| 6 | | | | |
| 10 | | | | |

### Sequence task
| Player | Accuracy |
|---|---:|
| Stateless | |
| N-gram | |
| GRM-H context off | |
| GRM-H context on | |

### Ablations
| Configuration | Score | Change vs full |
|---|---:|---:|
| Full v0.2 | | — |
| Bundle-only memory | | |
| Top-1 search | | |
| No context | | |
| No refinement | | |

## Errors tackled and solved

Full log: [04-errors-tackled-and-solved.md](04-errors-tackled-and-solved.md)

Step 1: (1) round widths drifted to 1/3/6/12, caught by the
cost-accounting test, fixed to 1/3/5/10/...; (2) threshold
tuning kept off test seeds via validation split. Full log
linked above.

## Limitations (open, on purpose)

- Early research code; synthetic tasks only, no real-world
  benchmark claims.
- Cleanup uses the true value codebook, same for all
  settings — fair for comparison, generous in absolute terms.
- Adaptive search cost is data-dependent: worst case is
  searching every partition (impossible/unknown keys), and
  the 0.15 threshold is calibrated for ~10 items/partition
  at dim 1024; other loads need re-validation.
- Temporal result still open: Pong context has not beaten
  linear yet (Step 2).
- Matched-parameter comparisons against GRU/Transformer/CTM
  class baselines are still pending; until then, no claim
  of superiority over those architectures.
- Single-machine, small-scale runs (dim 1024, n ≤ 1000).

## Conclusion

<!-- What v0.2 proved, what it disproved, what v0.3 should do.
     No claim beyond the tables above. -->

## Reproduce it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python experiments/run_all.py
.venv/bin/python experiments/make_charts.py
```

Outputs, charts, and terminal screenshots are saved in
`output/` and `results/`.
