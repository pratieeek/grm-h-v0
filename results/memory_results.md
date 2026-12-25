# Memory results (v0.2 Step 1: adaptive search)

dim=1024, 5 seeds, partitioned = about 10 items/partition.

| n | setting | partitions | search | noise | top-1 mean | std | avg partitions searched | stored (min) | overflow (max) |
|---|---|---|---|---|---|---|---|---|---|
| 100 | bundle | 1 | 1 | 0.0 | 0.774 | 0.0206 | 1 +- 0.0 | 100 | 0 |
| 100 | bundle | 1 | 1 | 0.1 | 0.528 | 0.056 | 1 +- 0.0 | 100 | 0 |
| 100 | partitioned | 10 | 1 | 0.0 | 1.0 | 0.0 | 1 +- 0.0 | 100 | 0 |
| 100 | partitioned | 10 | 1 | 0.1 | 0.588 | 0.0445 | 1 +- 0.0 | 100 | 0 |
| 100 | partitioned_top5 | 10 | 5 | 0.0 | 1.0 | 0.0 | 5 +- 0.0 | 100 | 0 |
| 100 | partitioned_top5 | 10 | 5 | 0.1 | 0.964 | 0.0185 | 5 +- 0.0 | 100 | 0 |
| 100 | partitioned_adaptive | 10 | 5 | 0.0 | 1.0 | 0.0 | 1 +- 0.0 | 100 | 0 |
| 100 | partitioned_adaptive | 10 | 5 | 0.1 | 1.0 | 0.0 | 2.32 +- 0.24 | 100 | 0 |
| 500 | bundle | 1 | 1 | 0.0 | 0.0632 | 0.0108 | 1 +- 0.0 | 500 | 0 |
| 500 | bundle | 1 | 1 | 0.1 | 0.036 | 0.0072 | 1 +- 0.0 | 500 | 0 |
| 500 | partitioned | 50 | 1 | 0.0 | 1.0 | 0.0 | 1 +- 0.0 | 500 | 0 |
| 500 | partitioned | 50 | 1 | 0.1 | 0.4368 | 0.0311 | 1 +- 0.0 | 500 | 0 |
| 500 | partitioned_top5 | 50 | 5 | 0.0 | 1.0 | 0.0 | 5 +- 0.0 | 500 | 0 |
| 500 | partitioned_top5 | 50 | 5 | 0.1 | 0.8068 | 0.018 | 5 +- 0.0 | 500 | 0 |
| 500 | partitioned_adaptive | 50 | 5 | 0.0 | 1.0 | 0.0 | 1 +- 0.0 | 500 | 0 |
| 500 | partitioned_adaptive | 50 | 5 | 0.1 | 0.998 | 0.0 | 5.04 +- 0.35 | 500 | 0 |
| 1000 | bundle | 1 | 1 | 0.0 | 0.0176 | 0.0023 | 1 +- 0.0 | 1000 | 0 |
| 1000 | bundle | 1 | 1 | 0.1 | 0.0136 | 0.0052 | 1 +- 0.0 | 1000 | 0 |
| 1000 | partitioned | 100 | 1 | 0.0 | 0.9998 | 0.0004 | 1 +- 0.0 | 999 | 1 |
| 1000 | partitioned | 100 | 1 | 0.1 | 0.3924 | 0.0103 | 1 +- 0.0 | 999 | 1 |
| 1000 | partitioned_top5 | 100 | 5 | 0.0 | 0.9998 | 0.0004 | 5 +- 0.0 | 999 | 1 |
| 1000 | partitioned_top5 | 100 | 5 | 0.1 | 0.729 | 0.0128 | 5 +- 0.0 | 999 | 1 |
| 1000 | partitioned_adaptive | 100 | 5 | 0.0 | 0.9998 | 0.0004 | 1.02 +- 0.04 | 999 | 1 |
| 1000 | partitioned_adaptive | 100 | 5 | 0.1 | 0.992 | 0.004 | 7.61 +- 0.67 | 999 | 1 |

Note: cleanup uses the true value codebook, same for all settings. partitioned = top-1 routing (original), partitioned_top5 = fixed top-5 search (v0.1 fix), partitioned_adaptive = expand 1/3/5/10/... until best match >= 0.15 (v0.2 Step 1, threshold from validation seeds 100-104).
