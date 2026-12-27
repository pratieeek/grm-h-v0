# CartPole benchmark: 4 agents x 5 seeds, matched step budget.
#
# Run from the project root:
#   python3 experiments/cartpole_test.py
#
# Writes results/cartpole_results.json + .md and the charts in
# output/v0.4/. Takes a few minutes; every agent gets the same
# 50,000 env steps, batch 64, gamma 0.99, same epsilon schedule.
# Learning rates differ per agent (see docs/v0.4/01-planning.md).

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grmh.cartpole import AGENTS, evaluate, train  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
MAX_STEPS = 50000
LABELS = {
    "linear": "Linear Q",
    "dqn": "DQN (MLP 128)",
    "grmh": "GRM-H context+memory",
    "adelic": "GRM-H + adelic gating",
}


def main():
    results = {}
    for name in AGENTS:
        rows = []
        for seed in SEEDS:
            t0 = time.time()
            agent, log = train(name, seed=seed, max_steps=MAX_STEPS, batch_size=64)
            clean, _, _ = evaluate(agent, episodes=20)
            obs5, _, _ = evaluate(agent, episodes=20, obs_noise=0.05)
            obs10, _, _ = evaluate(agent, episodes=20, obs_noise=0.10)
            act10, _, _ = evaluate(agent, episodes=20, action_noise=0.10)
            act20, _, _ = evaluate(agent, episodes=20, action_noise=0.20)
            rows.append({
                "seed": seed,
                "clean": clean, "obs_noise_05": obs5,
                "obs_noise_10": obs10, "action_noise_10": act10,
                "action_noise_20": act20,
                "episodes": len(log["train_scores"]),
                "eval_curve": log["eval_curve"],
                "n_params": log["n_params"], "n_fixed": log["n_fixed"],
                "seconds": round(time.time() - t0, 1),
            })
            print(f"{name} seed{seed}: clean {clean:.0f} "
                  f"obs.05 {obs5:.0f} obs.10 {obs10:.0f} "
                  f"act.10 {act10:.0f} act.20 {act20:.0f}", flush=True)
        results[name] = rows

    summary = {}
    for name, rows in results.items():
        summary[name] = {"label": LABELS[name]}
        for key in ("clean", "obs_noise_05", "obs_noise_10",
                    "action_noise_10", "action_noise_20"):
            vals = [r[key] for r in rows]
            summary[name][key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "per_seed": vals,
            }
        summary[name]["n_params"] = rows[0]["n_params"]
        summary[name]["n_fixed"] = rows[0]["n_fixed"]
        summary[name]["episodes_mean"] = float(
            np.mean([r["episodes"] for r in rows]))

    out = {"budget_steps": MAX_STEPS, "seeds": SEEDS,
           "summary": summary, "runs": results}
    (ROOT / "results" / "cartpole_results.json").write_text(
        json.dumps(out, indent=2))

    # Markdown table, same numbers as the JSON.
    lines = [
        "# CartPole results (v0.4)",
        "",
        f"Budget: {MAX_STEPS} env steps/agent, 5 seeds, greedy eval "
        "on 20 held-out episodes (max 500). Noise evals are on the "
        "trained agent, no retraining.",
        "",
        "| Agent | Clean | Obs noise .05 | Obs noise .10 | "
        "Action noise .10 | Action noise .20 | Trainable params |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in AGENTS:
        s = summary[name]
        def cell(k):
            return f"{s[k]['mean']:.0f} ± {s[k]['std']:.0f}"
        lines.append(
            f"| {s['label']} | {cell('clean')} | {cell('obs_noise_05')} "
            f"| {cell('obs_noise_10')} | {cell('action_noise_10')} "
            f"| {cell('action_noise_20')} | {s['n_params']} |")
    lines += ["", "Per-seed clean scores:", ""]
    for name in AGENTS:
        vals = ", ".join(f"{v:.0f}"
                         for v in summary[name]["clean"]["per_seed"])
        lines.append(f"- {LABELS[name]}: {vals}")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "cartpole_results.md").write_text(text)
    (ROOT / "output" / "v0.4" / "cartpole_results.md").write_text(text)
    print("\n" + text)
    make_charts(results, summary)


def make_charts(results, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = ROOT / "output" / "v0.4"
    outdir.mkdir(parents=True, exist_ok=True)
    names = list(AGENTS)
    labels = [LABELS[n] for n in names]
    colors = ["#8a8f98", "#3b6ea5", "#7c4dff", "#e07b39"]

    # 1) Clean score bars with seed spread.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = [summary[n]["clean"]["mean"] for n in names]
    stds = [summary[n]["clean"]["std"] for n in names]
    ax.bar(labels, means, yerr=stds, capsize=5, color=colors)
    for i, n in enumerate(names):
        for v in summary[n]["clean"]["per_seed"]:
            ax.plot(i, v, "ko", ms=4, alpha=0.6)
    ax.axhline(475, ls="--", color="green", lw=1)
    ax.text(3.4, 482, "solved = 475", ha="right", fontsize=9)
    ax.set_ylim(0, 540)
    ax.set_ylabel("greedy eval score / 500")
    ax.set_title("CartPole, 50k steps, 5 seeds (dots = seeds)")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.tight_layout()
    fig.savefig(outdir / "cartpole_clean.png", dpi=150)
    plt.close(fig)

    # 2) Learning curves, mean over seeds.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n, c in zip(names, colors):
        curves = [dict(r["eval_curve"]) for r in results[n]]
        steps = sorted(set().union(*[set(d) for d in curves]))
        # Align on the shared eval grid (multiples of 5000).
        grid = [s for s in steps if all(s in d for d in curves)]
        mean = [np.mean([d[s] for d in curves]) for s in grid]
        std = [np.std([d[s] for d in curves]) for s in grid]
        ax.plot(grid, mean, label=LABELS[n], color=c, lw=2)
        ax.fill_between(grid, np.array(mean) - std,
                        np.array(mean) + std, color=c, alpha=0.15)
    ax.axhline(475, ls="--", color="green", lw=1)
    ax.set_xlabel("training env steps")
    ax.set_ylabel("greedy eval score / 500")
    ax.set_title("Learning curves (mean ± std, 5 seeds)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "cartpole_curves.png", dpi=150)
    plt.close(fig)

    # 3) Noise robustness, grouped bars.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    keys = ["clean", "obs_noise_05", "obs_noise_10",
            "action_noise_10", "action_noise_20"]
    xlabels = ["clean", "obs .05", "obs .10", "act .10", "act .20"]
    width = 0.18
    for i, (n, c) in enumerate(zip(names, colors)):
        vals = [summary[n][k]["mean"] for k in keys]
        ax.bar(np.arange(len(keys)) + (i - 1.5) * width, vals,
               width=width, label=LABELS[n], color=c)
    ax.set_xticks(range(len(keys)), xlabels)
    ax.set_ylabel("greedy eval score / 500")
    ax.set_title("Robustness of trained agents (no retraining)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "cartpole_noise.png", dpi=150)
    plt.close(fig)
    print("charts written to", outdir)


if __name__ == "__main__":
    main()
