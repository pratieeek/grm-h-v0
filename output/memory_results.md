# Memory results (v0.1)

dim=1024, 5 seeds, partitioned = about 10 items/partition.

| n | setting | partitions | noise | top-1 mean | std | stored (min) | overflow (max) |
|---|---|---|---|---|---|---|---|
| 100 | bundle | 1 | 0.0 | 0.774 | 0.0206 | 100 | 0 |
| 100 | bundle | 1 | 0.1 | 0.528 | 0.056 | 100 | 0 |
| 100 | partitioned | 10 | 0.0 | 1.0 | 0.0 | 100 | 0 |
| 100 | partitioned | 10 | 0.1 | 0.588 | 0.0445 | 100 | 0 |
| 500 | bundle | 1 | 0.0 | 0.0632 | 0.0108 | 500 | 0 |
| 500 | bundle | 1 | 0.1 | 0.036 | 0.0072 | 500 | 0 |
| 500 | partitioned | 50 | 0.0 | 1.0 | 0.0 | 500 | 0 |
| 500 | partitioned | 50 | 0.1 | 0.4368 | 0.0311 | 500 | 0 |
| 1000 | bundle | 1 | 0.0 | 0.0176 | 0.0023 | 1000 | 0 |
| 1000 | bundle | 1 | 0.1 | 0.0136 | 0.0052 | 1000 | 0 |
| 1000 | partitioned | 100 | 0.0 | 0.9998 | 0.0004 | 999 | 1 |
| 1000 | partitioned | 100 | 0.1 | 0.3924 | 0.0103 | 999 | 1 |

Note: cleanup uses the true value codebook, same for both settings. Noisy-key recall is the known weak point (claim C2), watch that column.
