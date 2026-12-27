# Stabilising the collapsing CartPole seed (v0.4 follow-up).
#
# v0.4 GRM-H per-seed clean: 500, 500, 452, 495, 9. Seed 4 never
# learned. Two standard stabilisers, tested as an ablation so I
# can see which one (if either) actually fixes it:
#   base     - v0.4 exactly
#   double   - double-Q targets only
#   decay    - linear lr decay 0.005 -> 0.0005 only
#   both     - double-Q + lr decay
# Same 50k steps, batch 64, seeds 0-4, greedy eval 20 episodes.
#
# Run: python3 experiments/cartpole_stabilise.py

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grmh.cartpole import evaluate, train  # noqa: E402

VARIANTS = {
    "base":   dict(agent_kwargs={}, lr_final_frac=None),
    "double": dict(agent_kwargs={"double_q": True}, lr_final_frac=None),
    "decay":  dict(agent_kwargs={}, lr_final_frac=0.1),
    "both":   dict(agent_kwargs={"double_q": True}, lr_final_frac=0.1),
}
LABELS = {"base": "GRM-H v0.4 base", "double": "+ double-Q",
          "decay": "+ lr decay", "both": "+ double-Q + lr decay"}


def run_one(job):
    name, seed = job
    t0 = time.time()
    agent, log = train("grmh", seed=seed, max_steps=50000,
                       batch_size=64, **VARIANTS[name])
    clean, _, _ = evaluate(agent, episodes=20)
    obs10, _, _ = evaluate(agent, episodes=20, obs_noise=0.10)
    act20, _, _ = evaluate(agent, episodes=20, action_noise=0.20)
    print(f"{name} seed{seed}: clean {clean:.0f}", flush=True)
    return name, {"seed": seed, "clean": clean,
                  "obs_noise_10": obs10, "action_noise_20": act20,
                  "eval_curve": log["eval_curve"],
                  "seconds": round(time.time() - t0, 1)}


def main():
    # 20 runs at ~90s each; parallel across cores, results are
    # per-seed deterministic so order does not matter.
    from multiprocessing import Pool
    jobs = [(n, s) for n in VARIANTS for s in range(5)]
    with Pool(4) as pool:
        done = pool.map(run_one, jobs)
    results = {n: sorted([r for k, r in done if k == n],
                         key=lambda r: r["seed"]) for n in VARIANTS}

    summary = {}
    for name, rows in results.items():
        summary[name] = {"label": LABELS[name]}
        for key in ("clean", "obs_noise_10", "action_noise_20"):
            vals = [r[key] for r in rows]
            summary[name][key] = {"mean": float(np.mean(vals)),
                                  "std": float(np.std(vals)),
                                  "min": float(np.min(vals)),
                                  "per_seed": vals}
        summary[name]["solved"] = int(
            sum(1 for r in rows if r["clean"] >= 475))

    out = {"budget_steps": 50000, "seeds": list(range(5)),
           "summary": summary, "runs": results}
    (ROOT / "results" / "cartpole_stabilise.json").write_text(
        json.dumps(out, indent=2))

    lines = ["# CartPole stabilisation ablation (v0.4 follow-up)", "",
             "GRM-H only, 50k steps, batch 64, seeds 0-4, greedy "
             "eval 20 episodes. v0.4 base seed 4 collapsed to 9.", "",
             "| Variant | Clean | Worst seed | Solved /5 | Obs .10 | Act .20 |",
             "|---|---|---|---|---|---|"]
    for name in VARIANTS:
        s = summary[name]
        lines.append(
            f"| {s['label']} | {s['clean']['mean']:.0f} ± "
            f"{s['clean']['std']:.0f} | {s['clean']['min']:.0f} | "
            f"{s['solved']} | {s['obs_noise_10']['mean']:.0f} | "
            f"{s['action_noise_20']['mean']:.0f} |")
    lines += ["", "Per-seed clean scores:", ""]
    for name in VARIANTS:
        vals = ", ".join(f"{v:.0f}"
                         for v in summary[name]["clean"]["per_seed"])
        lines.append(f"- {LABELS[name]}: {vals}")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "cartpole_stabilise.md").write_text(text)
    (ROOT / "output" / "v0.4" / "cartpole_stabilise.md").write_text(text)
    print("\n" + text)
    make_chart(results, summary)


def make_chart(results, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = ROOT / "output" / "v0.4"
    names = list(VARIANTS)
    labels = [LABELS[n] for n in names]
    colors = ["#8a8f98", "#3b6ea5", "#e07b39", "#7c4dff"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5),
                             gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    means = [summary[n]["clean"]["mean"] for n in names]
    stds = [summary[n]["clean"]["std"] for n in names]
    ax.bar(labels, means, yerr=stds, capsize=5, color=colors)
    for i, n in enumerate(names):
        for v in summary[n]["clean"]["per_seed"]:
            ax.plot(i, v, "ko", ms=4, alpha=0.6)
    ax.axhline(475, ls="--", color="green", lw=1)
    ax.set_ylim(0, 540)
    ax.set_ylabel("greedy eval score / 500")
    ax.set_title("Stabilisation ablation (dots = seeds)")
    plt.setp(ax.get_xticklabels(), rotation=14, ha="right")

    ax = axes[1]
    for n, c in zip(names, colors):
        curves = [dict(r["eval_curve"]) for r in results[n]]
        grid = [s for s in sorted(set().union(*[set(d) for d in curves]))
                if all(s in d for d in curves)]
        mean = [np.mean([d[s] for d in curves]) for s in grid]
        std = [np.std([d[s] for d in curves]) for s in grid]
        ax.plot(grid, mean, label=LABELS[n], color=c, lw=2)
        ax.fill_between(grid, np.array(mean) - std,
                        np.array(mean) + std, color=c, alpha=0.15)
    ax.axhline(475, ls="--", color="green", lw=1)
    ax.set_xlabel("training env steps")
    ax.set_ylabel("greedy eval score / 500")
    ax.set_title("Learning curves (mean ± std, 5 seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "cartpole_stabilise.png", dpi=150)
    print("chart written to", outdir / "cartpole_stabilise.png")


if __name__ == "__main__":
    main()
