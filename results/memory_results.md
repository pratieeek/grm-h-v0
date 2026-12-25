# Memory results (v0.1)

dim=1024, 5 seeds, partitioned = about 10 items/partition.

| n | setting | partitions | search | noise | top-1 mean | std | stored (min) | overflow (max) |
|---|---|---|---|---|---|---|---|---|
| 100 | bundle | 1 | 1 | 0.0 | 0.774 | 0.0206 | 100 | 0 |
| 100 | bundle | 1 | 1 | 0.1 | 0.528 | 0.056 | 100 | 0 |
| 100 | partitioned | 10 | 1 | 0.0 | 1.0 | 0.0 | 100 | 0 |
| 100 | partitioned | 10 | 1 | 0.1 | 0.588 | 0.0445 | 100 | 0 |
| 100 | partitioned_top5 | 10 | 5 | 0.0 | 1.0 | 0.0 | 100 | 0 |
| 100 | partitioned_top5 | 10 | 5 | 0.1 | 0.964 | 0.0185 | 100 | 0 |
| 500 | bundle | 1 | 1 | 0.0 | 0.0632 | 0.0108 | 500 | 0 |
| 500 | bundle | 1 | 1 | 0.1 | 0.036 | 0.0072 | 500 | 0 |
| 500 | partitioned | 50 | 1 | 0.0 | 1.0 | 0.0 | 500 | 0 |
| 500 | partitioned | 50 | 1 | 0.1 | 0.4368 | 0.0311 | 500 | 0 |
| 500 | partitioned_top5 | 50 | 5 | 0.0 | 1.0 | 0.0 | 500 | 0 |
| 500 | partitioned_top5 | 50 | 5 | 0.1 | 0.8068 | 0.018 | 500 | 0 |
| 1000 | bundle | 1 | 1 | 0.0 | 0.0176 | 0.0023 | 1000 | 0 |
| 1000 | bundle | 1 | 1 | 0.1 | 0.0136 | 0.0052 | 1000 | 0 |
| 1000 | partitioned | 100 | 1 | 0.0 | 0.9998 | 0.0004 | 999 | 1 |
| 1000 | partitioned | 100 | 1 | 0.1 | 0.3924 | 0.0103 | 999 | 1 |
| 1000 | partitioned_top5 | 100 | 5 | 0.0 | 0.9998 | 0.0004 | 999 | 1 |
| 1000 | partitioned_top5 | 100 | 5 | 0.1 | 0.729 | 0.0128 | 999 | 1 |

Note: cleanup uses the true value codebook, same for all settings. partitioned = top-1 routing (original), partitioned_top5 = top-5 partition search (noisy-key fix, about 5x the cleanup work).
