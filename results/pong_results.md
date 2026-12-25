# Occluded Pong results (v0.1, simplified 1D)

| hidden steps | player | hit rate | std |
|---|---|---|---|
| 3 | stateless | 0.4618 | 0.0038 |
| 3 | linear | 0.9573 | 0.0032 |
| 3 | context | 0.883 | 0.006 |
| 6 | stateless | 0.2807 | 0.0062 |
| 6 | linear | 0.9012 | 0.0057 |
| 6 | context | 0.8375 | 0.0089 |
| 10 | stateless | 0.1926 | 0.0066 |
| 10 | linear | 0.8437 | 0.009 |
| 10 | context | 0.8375 | 0.0089 |

Linear extrapolation is the baseline GRM-H context must beat. 1D motion is too easy to show a gain, next step is a harder task (bounces while hidden, or 2D with spin/noise).
