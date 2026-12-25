# Adaptive threshold validation (seeds 100-104)

Chosen threshold: **0.15**. Under 10% noise, correct matches score p1 = 0.151-0.169 while the best wrong-partition match scores p99 = 0.123-0.144, so 0.15 sits between noise and real matches. Test seeds (0-4) were not used to pick it.

| n | noise | correct p1 | correct median | wrong p99 | wrong max | true rank <=5 | <=20 |
|---|---|---|---|---|---|---|---|
| 100 | 0.0 | 0.217 | 0.307 | 0.122 | 0.136 | 1.0 | 1.0 |
| 100 | 0.1 | 0.169 | 0.248 | 0.123 | 0.138 | 0.97 | 1.0 |
| 500 | 0.0 | 0.199 | 0.307 | 0.138 | 0.154 | 1.0 | 1.0 |
| 500 | 0.1 | 0.152 | 0.247 | 0.137 | 0.184 | 0.804 | 0.986 |
| 1000 | 0.0 | 0.199 | 0.308 | 0.143 | 0.17 | 1.0 | 1.0 |
| 1000 | 0.1 | 0.151 | 0.246 | 0.144 | 0.163 | 0.738 | 0.964 |
