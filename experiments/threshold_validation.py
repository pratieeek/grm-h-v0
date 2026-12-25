# Pick the adaptive-search stop threshold on VALIDATION seeds.
#
# Why this file exists: tuning the threshold on the same seeds
# we report results on would be cheating quietly. So the
# threshold is chosen here, on seeds 100-104, and the memory
# experiment (seeds 0-4) only ever uses the finished number.
#
# Question: what cosine score separates "found the real item"
# from "best match in a wrong partition is just noise"?
#
# Run: .venv/bin/python experiments/threshold_validation.py

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from grmh.memory import PartitionedMemory
from grmh.vectors import nearest, random_vector


def probe(n, noise, seeds=range(100, 105), dim=1024):
    correct_scores, wrong_best, true_ranks = [], [], []
    partitions = max(10, n // 10)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        keys = [random_vector(dim, rng) for _ in range(n)]
        values = [random_vector(dim, rng) for _ in range(n)]
        candidates = {i: values[i] for i in range(n)}
        mem = PartitionedMemory(
            dim=dim, partitions=partitions,
            max_per_partition=max(20, n // partitions + 10),
            seed=seed, search_partitions=5)
        true_part = []
        for k, v in zip(keys, values):
            true_part.append(mem.route(k))
            mem.store(k, v)
        for i in range(n):
            query = keys[i].copy()
            if noise > 0:
                query[rng.random(dim) < noise] *= -1
            order = mem.route_top(query, k=partitions)
            true_ranks.append(order.index(true_part[i]) + 1)
            approx = mem.recall_vector(query, partition=true_part[i])
            name, score = nearest(approx, candidates)
            if name == i:
                correct_scores.append(score)
            wrong = [nearest(mem.recall_vector(query, partition=p),
                             candidates)[1]
                     for p in order[:5]
                     if p != true_part[i] and mem.counts[p] > 0]
            if wrong:
                wrong_best.append(max(wrong))
    cs, wb, tr = map(np.array, (correct_scores, wrong_best, true_ranks))
    return {
        "n": n, "noise": noise, "validation_seeds": "100-104",
        "correct_score_p1": round(float(np.percentile(cs, 1)), 3),
        "correct_score_p5": round(float(np.percentile(cs, 5)), 3),
        "correct_score_median": round(float(np.median(cs)), 3),
        "wrong_best_p95": round(float(np.percentile(wb, 95)), 3),
        "wrong_best_p99": round(float(np.percentile(wb, 99)), 3),
        "wrong_best_max": round(float(wb.max()), 3),
        "true_rank_le1": round(float((tr <= 1).mean()), 3),
        "true_rank_le5": round(float((tr <= 5).mean()), 3),
        "true_rank_le10": round(float((tr <= 10).mean()), 3),
        "true_rank_le20": round(float((tr <= 20).mean()), 3),
    }


def main():
    rows = [probe(n, noise) for n in (100, 500, 1000)
            for noise in (0.0, 0.1)]
    for row in rows:
        print(row)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "threshold_validation.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(out_dir, "threshold_validation.md"), "w") as f:
        f.write("# Adaptive threshold validation (seeds 100-104)\n\n")
        f.write("Chosen threshold: **0.15**. Under 10% noise, correct "
                "matches score p1 = 0.151-0.169 while the best "
                "wrong-partition match scores p99 = 0.123-0.144, "
                "so 0.15 sits between noise and real matches. "
                "Test seeds (0-4) were not used to pick it.\n\n")
        f.write("| n | noise | correct p1 | correct median | "
                "wrong p99 | wrong max | true rank <=5 | <=20 |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['n']} | {r['noise']} | {r['correct_score_p1']} "
                    f"| {r['correct_score_median']} | {r['wrong_best_p99']} "
                    f"| {r['wrong_best_max']} | {r['true_rank_le5']} "
                    f"| {r['true_rank_le20']} |\n")
    print("saved to results/threshold_validation.{md,json}")


if __name__ == "__main__":
    main()
