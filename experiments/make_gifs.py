"""Animated GIFs for the README, plotted only from saved results.

Reads results/holdout_results.json and results/memory_results.json and
writes results/charts/holdout.gif + results/charts/memory_recall.gif.
No new experiments run here; every number shown is a measured result.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS = os.path.join(ROOT, "results", "charts")

# Dark, GitHub-friendly palette.
BG, FG, GRID = "#0d1117", "#e6edf3", "#30363d"
COLORS = {
    "grmh": "#3fb950",        # green - the agent under test
    "grmh_uniform": "#d29922",  # amber - ablation
    "dqn": "#58a6ff",         # blue - baseline
    "linear": "#8b949e",      # grey - baseline
    "partitioned": "#3fb950",
    "bundle": "#f85149",
}


def style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def holdout_gif():
    with open(os.path.join(ROOT, "results", "holdout_results.json")) as f:
        data = json.load(f)
    splits = ["A_train", "B1_mild_physics", "B2_hard_physics",
              "B3_wide_starts", "B4_mirror", "B5_extreme_physics",
              "B6_hard_plus_wide"]
    labels = ["A\ntrain", "B1 mild\nphysics", "B2 hard\nphysics",
              "B3 wide\nstarts", "B4\nmirror", "B5 extreme\nphysics",
              "B6 hard\n+ wide"]
    agents = ["grmh", "grmh_uniform", "dqn", "linear"]
    names = {"grmh": "GRM-H", "grmh_uniform": "GRM-H uniform replay (ablation)",
             "dqn": "DQN", "linear": "Linear Q"}
    means = {a: [data["summary"][a]["splits"][s]["mean"] for s in splits]
             for a in agents}
    stds = {a: [data["summary"][a]["splits"][s]["std"] for s in splits]
            for a in agents}

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=110)
    fig.patch.set_facecolor(BG)
    width = 0.19

    def frame(step):
        # step 0..len(splits): reveal one split at a time, then hold.
        ax.clear()
        style(ax)
        shown = min(step + 1, len(splits))
        for i, agent in enumerate(agents):
            xs = [x + (i - 1.5) * width for x in range(shown)]
            ax.bar(xs, means[agent][:shown], width=width,
                   yerr=stds[agent][:shown], capsize=2,
                   error_kw={"ecolor": FG, "lw": 0.8},
                   color=COLORS[agent], label=names[agent])
            for x, y in zip(xs, means[agent][:shown]):
                ax.text(x, y + 14, f"{y:.0f}", ha="center", va="bottom",
                        color=FG, fontsize=7)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels(labels, color=FG)
        ax.set_xlim(-0.6, len(splits) - 0.4)
        ax.set_ylim(0, 580)
        ax.set_ylabel("Mean score / 500 (5 seeds)", color=FG)
        ax.set_title("v0.5 holdout: train on A, zero-shot test on unseen B\n"
                     "mild shift retained (0.96) - large shift not (0.47)",
                     color=FG, fontsize=11, pad=12)
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG,
                  fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncols=2)
        fig.tight_layout()
        return []

    # Reveal splits, then hold the full chart for a few frames.
    frames = list(range(len(splits))) + [len(splits)] * 4
    anim = FuncAnimation(fig, frame, frames=frames, interval=900)
    out = os.path.join(CHARTS, "holdout.gif")
    anim.save(out, writer=PillowWriter(fps=1.2))
    plt.close(fig)
    print("wrote", out)


def memory_gif():
    with open(os.path.join(ROOT, "results", "memory_results.json")) as f:
        rows = json.load(f)
    # Exact-key recall (noise 0) as stored items grow.
    series = {}
    for setting in ("partitioned", "bundle"):
        pts = sorted((r["n"], r["top1_mean"]) for r in rows
                     if r["setting"] == setting and r["noise"] == 0.0)
        # Keep the best (adaptive/top-k) entry per n.
        best = {}
        for n, v in pts:
            best[n] = max(best.get(n, 0.0), v)
        series[setting] = sorted(best.items())

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=110)
    fig.patch.set_facecolor(BG)
    ns = [n for n, _ in series["partitioned"]]

    def frame(step):
        ax.clear()
        style(ax)
        shown = min(step + 1, len(ns))
        for setting, label in (("partitioned", "Partitioned memory"),
                               ("bundle", "Single bundle")):
            pts = series[setting][:shown]
            ax.plot([n for n, _ in pts], [v for _, v in pts], marker="o",
                    linewidth=2.4, markersize=7, color=COLORS[setting],
                    label=label)
            for n, v in pts:
                ax.annotate(f"{v:.4f}".rstrip("0").rstrip("."), (n, v),
                            textcoords="offset points", xytext=(0, 9),
                            ha="center", color=FG, fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], color=FG)
        ax.set_xlim(ns[0] * 0.8, ns[-1] * 1.25)
        ax.set_ylim(0, 1.12)
        ax.set_xlabel("Stored items", color=FG)
        ax.set_ylabel("Exact-key recall", color=FG)
        ax.set_title("Partitioned memory stays near-perfect\n"
                     "while a single bundle collapses",
                     color=FG, fontsize=11, pad=12)
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG,
                  fontsize=9, loc="lower left")
        fig.tight_layout()
        return []

    frames = list(range(len(ns))) + [len(ns)] * 4
    anim = FuncAnimation(fig, frame, frames=frames, interval=900)
    out = os.path.join(CHARTS, "memory_recall.gif")
    anim.save(out, writer=PillowWriter(fps=1.2))
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    os.makedirs(CHARTS, exist_ok=True)
    holdout_gif()
    memory_gif()
