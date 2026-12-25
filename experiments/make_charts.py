# Make simple charts from the results we already have.
# I kept this separate from the experiments on purpose - plotting
# should never change the numbers, only show them clearly.
#
# Run: .venv/bin/python experiments/make_charts.py
# Needs matplotlib (see requirements.txt).

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, we just save PNG files
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = RESULTS / "charts"

# Dark background looks better in VS Code / slides, and matches
# the editor theme Prateek is using. Keep colours consistent
# across all charts so partitioned/context is always the same blue.
plt.rcParams.update(
    {
        "figure.facecolor": "#111827",
        "axes.facecolor": "#111827",
        "savefig.facecolor": "#111827",
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "axes.edgecolor": "#4b5563",
        "grid.color": "#374151",
        "font.size": 11,
    }
)

BLUE = "#38bdf8"    # our method
ORANGE = "#fb923c"  # noisy / warning
GREY = "#9ca3af"    # weak baseline
GREEN = "#4ade80"   # strong baseline (linear pong)


def load(name):
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"missing {path} - run the experiments first")
    with open(path) as f:
        return json.load(f)


def pick(rows, **want):
    # small helper, avoids repeating the same filter everywhere
    picked = [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    if not picked:
        # Better to stop than draw an empty/misleading chart.
        raise SystemExit(f"no result rows match {want}, re-run experiments")
    return picked


def finish(fig, name):
    CHARTS.mkdir(parents=True, exist_ok=True)
    out = CHARTS / name
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


def memory_chart(rows):
    # exact-key recall vs number of stored items
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for setting, colour, label in [
        ("partitioned", BLUE, "Partitioned memory (ours)"),
        ("bundle", GREY, "Single bundle (baseline)"),
    ]:
        data = sorted(pick(rows, setting=setting, noise=0.0), key=lambda r: r["n"])
        ax.errorbar(
            [r["n"] for r in data],
            [r["top1_mean"] for r in data],
            yerr=[r["top1_std"] for r in data],
            marker="o",
            linewidth=2.5,
            capsize=4,
            color=colour,
            label=label,
        )
        for r in data:
            ax.annotate(f'{r["top1_mean"]:.3f}', (r["n"], r["top1_mean"]),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9)

    ax.set_title("Memory recall vs stored items (exact key)\n"
                 "dim=1024, 5 seeds, error bars = std")
    ax.set_xlabel("Stored items (n)")
    ax.set_ylabel("Top-1 recall")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xticks(sorted({r["n"] for r in rows}))
    ax.grid(True, alpha=0.5)
    ax.legend(framealpha=0.2)
    finish(fig, "memory_recall_vs_n.png")


def noisy_chart(rows):
    # this is the honest weak point, so show it on its own chart
    # instead of hiding it inside the good-looking one above
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for setting, noise, colour, label, style in [
        ("partitioned", 0.0, BLUE, "Partitioned, exact key", "-"),
        ("partitioned_adaptive", 0.1, BLUE, "Adaptive search, 10% noisy key (v0.2)", "-"),
        ("partitioned_top5", 0.1, GREEN, "Top-5 search, 10% noisy key (v0.1 fix)", "-"),
        ("partitioned", 0.1, ORANGE, "Top-1 routing, 10% noisy key (before)", "--"),
        ("bundle", 0.1, GREY, "Single bundle, 10% noisy key", ":"),
    ]:
        data = sorted(pick(rows, setting=setting, noise=noise), key=lambda r: r["n"])
        ax.errorbar(
            [r["n"] for r in data],
            [r["top1_mean"] for r in data],
            yerr=[r["top1_std"] for r in data],
            marker="o",
            linewidth=2.5,
            linestyle=style,
            capsize=4,
            color=colour,
            label=label,
        )

    ax.set_title("Noisy-key recall: adaptive partition search (v0.2 Step 1)\n"
                 "10% of key bits flipped, dim=1024, 5 seeds")
    ax.set_xlabel("Stored items (n)")
    ax.set_ylabel("Top-1 recall")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xticks(sorted({r["n"] for r in rows}))
    ax.grid(True, alpha=0.5)
    ax.legend(framealpha=0.2)
    finish(fig, "memory_noisy_recall.png")


def pong_chart(rows):
    # grouped bars are easier to read here than lines, only 3 x values
    fig, ax = plt.subplots(figsize=(8, 4.8))
    # take the hidden values from the data, not hard-coded
    hidden = sorted({r["hidden_steps"] for r in rows})
    players = [
        ("context", BLUE, "GRM context (ours)"),
        ("linear", GREEN, "Linear extrapolation (baseline to beat)"),
        ("stateless", GREY, "Stateless (weak baseline)"),
    ]
    width = 0.25
    for i, (player, colour, label) in enumerate(players):
        data = {r["hidden_steps"]: r for r in pick(rows, player=player)}
        x = [h + (i - 1) * width for h in hidden]
        vals = [data[h]["hit_rate_mean"] for h in hidden]
        errs = [data[h]["hit_rate_std"] for h in hidden]
        bars = ax.bar(x, vals, width=width, color=colour, label=label,
                      yerr=errs, capsize=3, error_kw={"ecolor": "white", "alpha": 0.7})
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}",
                    ha="center", fontsize=8)

    ax.set_title("Occluded Pong hit rate (simplified 1D)\n"
                 "Context does not beat linear yet - honest result, 5 seeds")
    ax.set_xlabel("Hidden steps (ball not visible)")
    ax.set_ylabel("Hit rate")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(hidden)
    ax.grid(axis="y", alpha=0.5)
    ax.legend(framealpha=0.2, fontsize=9)
    finish(fig, "pong_hit_rate.png")


def adaptive_cost_chart(rows):
    # Recall gain is only honest next to its cost: how many
    # partitions adaptive search actually looked at, per query.
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for noise, colour, label in [(0.0, BLUE, "Exact key"),
                                 (0.1, ORANGE, "10% noisy key")]:
        data = sorted(pick(rows, setting="partitioned_adaptive",
                           noise=noise), key=lambda r: r["n"])
        ax.errorbar([r["n"] for r in data],
                    [r["avg_searched_mean"] for r in data],
                    yerr=[r["avg_searched_std"] for r in data],
                    marker="o", linewidth=2.5, capsize=4,
                    color=colour, label=label)
        for r in data:
            ax.annotate(f'{r["avg_searched_mean"]:.2f}',
                        (r["n"], r["avg_searched_mean"]),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9)
    ax.axhline(5, color=GREEN, linestyle="--", linewidth=1.5,
               label="Fixed top-5 cost (v0.1)")
    ax.set_title("Adaptive search cost: avg partitions searched per query\n"
                 "dim=1024, 5 seeds, error bars = std")
    ax.set_xlabel("Stored items (n)")
    ax.set_ylabel("Avg partitions searched")
    ax.set_xticks(sorted({r["n"] for r in rows}))
    ax.grid(True, alpha=0.5)
    ax.legend(framealpha=0.2)
    finish(fig, "adaptive_search_cost.png")


def summary_chart(mem, pong):
    # one-page summary for pitching - all three stories side by side,
    # including the two where we are not winning yet
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    for setting, colour in [("partitioned", BLUE), ("bundle", GREY)]:
        data = sorted(pick(mem, setting=setting, noise=0.0), key=lambda r: r["n"])
        ax.plot([r["n"] for r in data], [r["top1_mean"] for r in data],
                marker="o", linewidth=2.5, color=colour, label=setting)
    ax.set_title("Exact-key memory")
    ax.set_xlabel("n")
    ax.set_ylabel("Top-1 recall")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.5)
    ax.legend(framealpha=0.2)

    ax = axes[1]
    for setting, colour, label in [
            ("partitioned_adaptive", BLUE, "adaptive (v0.2)"),
            ("partitioned_top5", GREEN, "top-5 search (v0.1)"),
            ("partitioned", ORANGE, "top-1 routing (before)")]:
        data = sorted(pick(mem, setting=setting, noise=0.1),
                      key=lambda r: r["n"])
        ax.plot([r["n"] for r in data], [r["top1_mean"] for r in data],
                marker="o", linewidth=2.5, color=colour, label=label)
    ax.set_title("Noisy-key memory (10% flipped)")
    ax.set_xlabel("n")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.5)
    ax.legend(framealpha=0.2)

    ax = axes[2]
    for player, colour in [("context", BLUE), ("linear", GREEN), ("stateless", GREY)]:
        data = sorted(pick(pong, player=player), key=lambda r: r["hidden_steps"])
        ax.plot([r["hidden_steps"] for r in data], [r["hit_rate_mean"] for r in data],
                marker="o", linewidth=2.5, color=colour, label=player)
    ax.set_title("Occluded Pong hit rate")
    ax.set_xlabel("hidden steps")
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.5)
    ax.legend(framealpha=0.2)

    fig.suptitle("GRM-H results summary - v0.2 Step 1 adaptive search (5 seeds each)", fontsize=14)
    finish(fig, "summary.png")


if __name__ == "__main__":
    memory = load("memory_results.json")
    pong = load("pong_results.json")
    memory_chart(memory)
    noisy_chart(memory)
    adaptive_cost_chart(memory)
    pong_chart(pong)
    summary_chart(memory, pong)
