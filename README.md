# GRM-H v0.1

By Prateek Rai.

Small from-scratch implementation of the frozen GRM-H v0 definition:
representation map + partitioned HDC memory + GRM context + CTM
refinement. No LLM at runtime, no backprop in the core.

## Where things are

```
src/grmh/        the actual code
  vectors.py         bipolar vector helpers (bind, cosine, nearest)
  representation.py  token name -> fixed vector
  memory.py          partitioned HDC memory
  context.py         GRM context state + Hebbian relation matrix
  refine.py          CTM refinement (simple version, for now)
  model.py           GRMH class wiring it all together
tests/           unit tests
experiments/     memory_test.py, pong_test.py, run_all.py, make_charts.py
results/         experiment outputs land here
docs/            design notes
output/          terminal output + chart screenshots
.vscode/         editor settings + run/debug configs
```

Open this folder in VS Code (`code .` from inside v0.1) and use the
Run panel, or just use the terminal commands below.

## Run it

Needs Python 3 and numpy. Use the project venv, the system python
on the laptop does not have numpy and imports will fail with
`ModuleNotFoundError: No module named 'numpy'`.

```bash
python3 -m venv .venv                   # first time only
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover tests   # tests
.venv/bin/python experiments/run_all.py       # both experiments
.venv/bin/python experiments/make_charts.py   # charts from results
```

VS Code is already pointed at `.venv/bin/python` in
`.vscode/settings.json`, so the Run panel and test discovery
use the right interpreter.

Results are written into `results/` as .md/.csv/.json.

## Status / honest notes

- Memory: partitioned store, routing by prototype similarity.
  Overflow is reported, never silently dropped.
- Noisy-key recall is the known weak point, that is claim C2.
- CTM refinement is a simple placeholder so we can ablate it.
- Pong test is simplified 1D. Linear extrapolation is the baseline
  to beat, stateless is not enough.
- Nothing here is a claim yet. Numbers only count with seeds,
  matched params/compute, and strong baselines.

## Charts

Readable graphs live in `results/charts/`:

- `summary.png` - one-page summary for pitching
- `memory_recall_vs_n.png` - exact-key recall vs stored items
- `memory_noisy_recall.png` - noisy-key weak point (claim C2)
- `pong_hit_rate.png` - occluded Pong, context vs linear vs stateless

Regenerate them any time from the saved JSON results:

```bash
.venv/bin/python experiments/make_charts.py
```

Charts only plot the saved numbers, they do not re-run experiments.
Error bars are std over 5 seeds. Honest read: partitioned memory
is near-perfect on exact keys, noisy keys drop a lot, and Pong
context does not beat the linear baseline yet.

In VS Code, Jupyter is already installed for notebooks, and
Data Wrangler can open the CSV/JSON results as a table.

## Author

Prateek Rai
