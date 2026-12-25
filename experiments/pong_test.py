# Occluded Pong, very simplified.
#
# Ball moves in 1D (y only), paddle has to be at the right y when
# the ball arrives. The ball is hidden for the last `hidden` steps,
# so the player has to extrapolate from memory/context.
#
# Three players:
#   stateless - just stays at the last seen position
#   linear    - straight line extrapolation (the baseline to beat,
#               it was already ~0.99 in the first sanity test)
#   context   - smoothed velocity estimate, our stand-in for GRM
#               context until the real one is wired to this task
#
# Honest expectation: context will not beat linear here, 1D motion
# is too easy. This script exists so we have the harness and the
# baseline numbers ready before making the task harder.

import json
import os
import statistics

import numpy as np


TOTAL_STEPS = 20


def play(hidden, player, trials=2000, seed=0):
    # Need at least 2 sightings, linear/context use seen[-2].
    if not 0 <= hidden <= TOTAL_STEPS - 2:
        raise ValueError(f"hidden must be 0..{TOTAL_STEPS - 2}, got {hidden}")
    if player not in ("stateless", "linear", "context"):
        raise ValueError(f"unknown player: {player}")
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        y = rng.uniform(0.2, 0.8)
        vy = rng.uniform(-0.03, 0.03)
        seen = []
        for step in range(TOTAL_STEPS):
            if step < TOTAL_STEPS - hidden:
                seen.append(y)
            y += vy
            # bounce off top/bottom walls
            if y < 0 or y > 1:
                vy = -vy
                y = min(max(y, 0.0), 1.0)
        final_y = y

        if player == "stateless":
            guess = seen[-1]
        elif player == "linear":
            velocity = seen[-1] - seen[-2]
            guess = seen[-1] + velocity * hidden
        elif player == "context":
            # Exponentially smoothed velocity over recent sightings.
            velocity = 0.0
            for a, b in zip(seen, seen[1:]):
                velocity = 0.7 * velocity + 0.3 * (b - a)
            guess = seen[-1] + velocity * hidden

        guess = min(max(guess, 0.0), 1.0)
        if abs(guess - final_y) < 0.05:   # paddle half-height
            hits += 1
    return hits / trials


def main():
    rows = []
    for hidden in (3, 6, 10):
        for player in ("stateless", "linear", "context"):
            scores = [play(hidden, player, seed=s) for s in range(5)]
            row = {
                "hidden_steps": hidden, "player": player,
                "hit_rate_mean": round(statistics.mean(scores), 4),
                "hit_rate_std": round(statistics.pstdev(scores), 4),
                "seeds": 5,
            }
            rows.append(row)
            print(row)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "pong_results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(out_dir, "pong_results.md"), "w") as f:
        f.write("# Occluded Pong results (v0.1, simplified 1D)\n\n")
        f.write("| hidden steps | player | hit rate | std |\n")
        f.write("|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['hidden_steps']} | {r['player']} "
                    f"| {r['hit_rate_mean']} | {r['hit_rate_std']} |\n")
        f.write("\nLinear extrapolation is the baseline GRM-H context "
                "must beat. 1D motion is too easy to show a gain, "
                "next step is a harder task (bounces while hidden, "
                "or 2D with spin/noise).\n")
    print("saved to results/pong_results.{md,json}")


if __name__ == "__main__":
    main()
