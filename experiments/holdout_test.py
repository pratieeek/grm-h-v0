# Holdout generalisation test (v0.5).
#
# Train on standard CartPole (A), freeze, test zero-shot on
# physics the agent never saw (B1/B2), unseen start states (B3),
# and mirrored states (B4). No retraining on any B split.
# Design and pass/fail criteria: docs/v0.5/01-planning.md,
# written before this ran.
#
# Run: python3 experiments/holdout_test.py
# Quick smoke run: python3 experiments/holdout_test.py --quick

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grmh.cartpole import evaluate, train  # noqa: E402

# Stabilised v0.4 GRM-H config (490 +- 16 on A).
GRMH_KW = {"proj_scale": 1.0, "double_q": True}

AGENTS = {
    "linear": dict(agent="linear"),
    "dqn": dict(agent="dqn"),
    "grmh": dict(agent="grmh", agent_kwargs=GRMH_KW,
                 lr_final_frac=0.1),
    "grmh_no_context": dict(
        agent="grmh",
        agent_kwargs={**GRMH_KW, "context_weight": 0.0},
        lr_final_frac=0.1),
    "grmh_uniform": dict(agent="grmh", agent_kwargs=GRMH_KW,
                         lr_final_frac=0.1,
                         partitioned_replay=False),
}
LABELS = {"linear": "Linear Q", "dqn": "DQN (MLP 128)",
          "grmh": "GRM-H (stabilised)",
          "grmh_no_context": "GRM-H no-context (ablation)",
          "grmh_uniform": "GRM-H uniform replay (ablation)"}

SPLITS = {
    "A_train": dict(),
    "B1_mild_physics": dict(env_kwargs=dict(
        gravity=12.0, mass_pole=0.15, half_length=0.6,
        force_mag=9.0)),
    "B2_hard_physics": dict(env_kwargs=dict(
        gravity=15.0, mass_pole=0.2, half_length=0.75,
        force_mag=8.0)),
    "B3_wide_starts": dict(env_kwargs=dict(init_range=0.25)),
    "B4_mirror": dict(mirror=True),
    # Added after the 1-seed/5k smoke run hit the 500 ceiling on
    # B1/B2 (see docs/v0.5/03-errors...). B5/B6 are exploratory;
    # the pre-registered pass/fail still uses B1 + B4.
    "B5_extreme_physics": dict(env_kwargs=dict(
        gravity=25.0, mass_pole=0.5, half_length=1.25,
        force_mag=5.0)),
    "B6_hard_plus_wide": dict(env_kwargs=dict(
        gravity=15.0, mass_pole=0.2, half_length=0.75,
        force_mag=8.0, init_range=0.25)),
}


def weights_snapshot(agent):
    # Flat copy of every trainable array, to prove evaluation
    # does not change the agent (no retraining on B).
    parts = []
    for name in ("W", "W1", "b1", "W2", "b2", "W3", "b3"):
        if hasattr(agent, name):
            parts.append(getattr(agent, name).ravel().copy())
    return np.concatenate(parts)


def run_one(job):
    name, seed, steps = job
    t0 = time.time()
    cfg = dict(AGENTS[name])
    agent_name = cfg.pop("agent")
    agent, log = train(agent_name, seed=seed, max_steps=steps,
                       batch_size=64, **cfg)
    before = weights_snapshot(agent)
    scores = {}
    for split, kw in SPLITS.items():
        mean, _, _ = evaluate(agent, episodes=20, **kw)
        scores[split] = mean
    unchanged = bool(np.array_equal(before, weights_snapshot(agent)))
    print(f"{name} seed{seed}: " + " ".join(
        f"{k}={v:.0f}" for k, v in scores.items()), flush=True)
    return name, {"seed": seed, "scores": scores,
                  "weights_unchanged_by_eval": unchanged,
                  "n_params": log["n_params"],
                  "n_fixed": log["n_fixed"],
                  "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="1 seed, 5k steps, smoke test only")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=50000)
    args = ap.parse_args()
    seeds = list(range(1 if args.quick else args.seeds))
    steps = 5000 if args.quick else args.steps

    from multiprocessing import Pool
    jobs = [(n, s, steps) for n in AGENTS for s in seeds]
    with Pool(4) as pool:
        done = pool.map(run_one, jobs)
    results = {n: sorted([r for k, r in done if k == n],
                         key=lambda r: r["seed"]) for n in AGENTS}

    summary = {}
    for name, rows in results.items():
        summary[name] = {"label": LABELS[name], "splits": {}}
        for split in SPLITS:
            vals = [r["scores"][split] for r in rows]
            summary[name]["splits"][split] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "per_seed": vals}
        a = summary[name]["splits"]["A_train"]["mean"]
        for split in SPLITS:
            m = summary[name]["splits"][split]["mean"]
            summary[name]["splits"][split]["retention_vs_A"] = (
                float(m / a) if a > 0 else None)
            summary[name]["splits"][split]["gap_vs_A"] = float(a - m)

    out = {"budget_steps": steps, "batch_size": 64, "seeds": seeds,
           "eval_episodes_per_split": 20,
           "train_distribution": "standard CartPole only",
           "splits": {k: str(v) for k, v in SPLITS.items()},
           "summary": summary, "runs": results}
    suffix = "_quick" if args.quick else ""
    (ROOT / "results" / f"holdout_results{suffix}.json").write_text(
        json.dumps(out, indent=2))

    lines = ["# Holdout generalisation results (v0.5)", "",
             f"Train A only, {steps} steps, batch 64, "
             f"seeds {seeds}, greedy eval 20 episodes/split, "
             "zero-shot on B. No retraining on B "
             "(weights verified unchanged by evaluation).", "",
             "| Agent | " + " | ".join(SPLITS) +
             " | B1 retention |",
             "|---|" + "---:|" * (len(SPLITS) + 1)]
    for name in AGENTS:
        s = summary[name]["splits"]
        cells = " | ".join(
            f"{s[k]['mean']:.0f} ± {s[k]['std']:.0f}" for k in SPLITS)
        lines.append(f"| {LABELS[name]} | {cells} | "
                     f"{s['B1_mild_physics']['retention_vs_A']:.2f} |")
    lines += ["", "Per-seed scores:", ""]
    for name in AGENTS:
        for split in SPLITS:
            vals = ", ".join(
                f"{v:.0f}" for v in
                summary[name]["splits"][split]["per_seed"])
            lines.append(f"- {LABELS[name]} {split}: {vals}")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / f"holdout_results{suffix}.md").write_text(text)
    print("\n" + text)
    if not args.quick:
        make_chart(summary)


def make_chart(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(AGENTS)
    splits = list(SPLITS)
    x = np.arange(len(splits))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, name in enumerate(names):
        means = [summary[name]["splits"][s]["mean"] for s in splits]
        stds = [summary[name]["splits"][s]["std"] for s in splits]
        ax.bar(x + (i - 2) * width, means, width, yerr=stds,
               capsize=3, label=LABELS[name])
        for j, s in enumerate(splits):
            for v in summary[name]["splits"][s]["per_seed"]:
                ax.plot(x[j] + (i - 2) * width, v, "ko", ms=3,
                        alpha=0.55)
    ax.axhline(475, ls="--", color="green", lw=1,
               label="solved (475)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n", 1) for s in splits],
                       fontsize=8)
    ax.set_ylabel("greedy eval score / 500 (mean ± std, dots = seeds)")
    ax.set_title("Holdout generalisation: train A, test unseen B "
                 "(zero-shot)")
    ax.set_ylim(0, 560)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = ROOT / "results" / "charts" / "holdout.png"
    fig.savefig(out, dpi=150)
    print("chart written to", out)


if __name__ == "__main__":
    main()
