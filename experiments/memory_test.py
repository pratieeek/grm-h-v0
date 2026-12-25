# Memory experiment: partitioned memory vs one big bundle.
#
# This is Track 1 from the benchmark plan (claims C1/C2).
# Partitions scale with n here (about 10 items per partition),
# because the first sanity test showed fixed partitions collapse
# as n grows. That scaling rule is part of what we are testing.
#
# "partitioned" searches only the top-1 routed partition (the
# original v0.1 behaviour). "partitioned_top5" searches the top
# 5, which is the noisy-key fix. "partitioned_adaptive" is the
# v0.2 Step 1 change: expand 1 -> 3 -> 5 -> 10 -> ... until the
# best match scores >= 0.15 (threshold picked on validation
# seeds, see threshold_validation.py). Keeping all of them in
# the same run means before/after numbers come from identical
# keys and seeds, and the adaptive cost (average partitions
# searched) is reported next to its recall.
#
# Run from the v0.1 folder:  .venv/bin/python experiments/memory_test.py

import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from grmh.memory import PartitionedMemory
from grmh.vectors import random_vector


def run_one(n, partitions, dim, noise, seed, search=1, adaptive=False):
    rng = np.random.default_rng(seed)
    keys = [random_vector(dim, rng) for _ in range(n)]
    values = [random_vector(dim, rng) for _ in range(n)]
    candidates = {i: values[i] for i in range(n)}

    mem = PartitionedMemory(
        dim=dim, partitions=partitions,
        max_per_partition=max(20, n // max(partitions, 1) + 10),
        seed=seed, search_partitions=search, adaptive=adaptive,
    )
    stored = sum(1 for k, v in zip(keys, values) if mem.store(k, v))

    correct = 0
    searched = []
    for i in range(n):
        query = keys[i].copy()
        if noise > 0:
            # Flip a fraction of the key bits = noisy key.
            flips = rng.random(dim) < noise
            query[flips] *= -1
        name, _ = mem.recall(query, candidates)
        searched.append(mem.last_search_stats["searched_partitions"])
        if name == i:
            correct += 1
    return (correct / n, stored, mem.stats()["overflow"],
            statistics.mean(searched))


def main():
    dim = 1024
    seeds = list(range(5))
    rows = []

    for n in (100, 500, 1000):
        for label, partitions, search, adaptive in (
                ("bundle", 1, 1, False),
                ("partitioned", max(10, n // 10), 1, False),
                ("partitioned_top5", max(10, n // 10), 5, False),
                ("partitioned_adaptive", max(10, n // 10), 5, True)):
            for noise in (0.0, 0.1):
                runs = [run_one(n, partitions, dim, noise, s, search,
                                adaptive)
                        for s in seeds]
                scores = [r[0] for r in runs]
                row = {
                    "n": n, "setting": label, "partitions": partitions,
                    "search_partitions": search,
                    "dim": dim, "noise": noise,
                    "top1_mean": round(statistics.mean(scores), 4),
                    "top1_std": round(statistics.pstdev(scores), 4),
                    "seeds": len(seeds),
                    # Record overflow too. If items were dropped,
                    # recall over all n is not the whole story and
                    # we should be able to see that in the results.
                    "stored_min": min(r[1] for r in runs),
                    "overflow_max": max(r[2] for r in runs),
                    # Cost next to recall. For fixed search this
                    # is just the fixed width; for adaptive it is
                    # the real average work per query.
                    "avg_searched_mean": round(
                        statistics.mean(r[3] for r in runs), 2),
                    "avg_searched_std": round(
                        statistics.pstdev([r[3] for r in runs]), 2),
                }
                rows.append(row)
                print(row)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "memory_results.json"), "w") as f:
        json.dump(rows, f, indent=2)

    with open(os.path.join(out_dir, "memory_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(out_dir, "memory_results.md"), "w") as f:
        f.write("# Memory results (v0.2 Step 1: adaptive search)\n\n")
        f.write(f"dim={dim}, 5 seeds, partitioned = about 10 items/partition.\n\n")
        f.write("| n | setting | partitions | search | noise | top-1 mean | std "
                "| avg partitions searched | stored (min) | overflow (max) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['n']} | {r['setting']} | {r['partitions']} "
                    f"| {r['search_partitions']} "
                    f"| {r['noise']} | {r['top1_mean']} | {r['top1_std']} "
                    f"| {r['avg_searched_mean']} +- {r['avg_searched_std']} "
                    f"| {r['stored_min']} | {r['overflow_max']} |\n")
        f.write("\nNote: cleanup uses the true value codebook, same for "
                "all settings. partitioned = top-1 routing (original), "
                "partitioned_top5 = fixed top-5 search (v0.1 fix), "
                "partitioned_adaptive = expand 1/3/5/10/... until best "
                "match >= 0.15 (v0.2 Step 1, threshold from validation "
                "seeds 100-104).\n")

    print("saved to results/memory_results.{md,csv,json}")


if __name__ == "__main__":
    main()
