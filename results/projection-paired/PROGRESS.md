# H100 paired projection measurements

State: **collecting**. Accepted 8 checkpoints, including 5/9 historical timing pairs. Complete six-width seeds: 0.
Measured paired windows: 20. Coordinated CUDA events: 2.12 min. Measured wall time: 2.12 min. In-window NVML samples: 126.

## Fresh historical controls

| Width | Seed | Original gain | Repeat gain | Difference (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | [178](raw/records/historical-w4096-s178.json) | +1.256% | +1.386% | +0.130 |
| 6,144 | [186](raw/records/historical-w6144-s186.json) | +0.921% | +0.806% | -0.115 |
| 12,288 | [182](raw/records/historical-w12288-s182.json) | +0.535% | +0.686% | +0.150 |
| 6,144 | [187](raw/records/historical-w6144-s187.json) | +0.911% | +0.922% | +0.011 |
| 12,288 | [183](raw/records/historical-w12288-s183.json) | +0.362% | +0.344% | -0.018 |

## Common-seed fused throughput gain over the split chain

| Seed | 4,096 | 5,120 | 6,144 | 8,192 | 11,008 | 12,288 | 4,096 minus 12,288 (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

The original timing controls use six-second periods. Fresh paired timings use 48-second periods. Each group uses its own matched split and fused baselines. Diagnostic sample coverage and all device fields are available in each timing record.

[Registered plan](../../experiments/projection-paired/PLAN.md) · [Machine-readable results](summary.json) · [Paired comparisons CSV](comparisons.csv) · [Period-level CSV](periods.csv) · [Original periods and device readings](raw/records) · [Submission receipts](raw/attempts) · [Tracking issue](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/68)
