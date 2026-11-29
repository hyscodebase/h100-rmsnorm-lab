# H100 paired projection measurements

State: **collecting**. Accepted 1 checkpoints, including 0/9 historical timing pairs. Complete six-width seeds: 0.
Measured paired windows: 0. Coordinated CUDA events: 0.00 min. Measured wall time: 0.00 min. In-window NVML samples: 0.

## Fresh historical controls

| Width | Seed | Original gain | Repeat gain | Difference (pp) |
| ---: | ---: | ---: | ---: | ---: |

## Common-seed fused throughput gain over the split chain

| Seed | 4,096 | 5,120 | 6,144 | 8,192 | 11,008 | 12,288 | 4,096 minus 12,288 (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

The original timing controls use six-second periods. Fresh paired timings use 48-second periods. Each group uses its own matched split and fused baselines. Diagnostic sample coverage and all device fields are available in each timing record.

[Registered plan](../../experiments/projection-paired/PLAN.md) · [Machine-readable results](summary.json) · [Paired comparisons CSV](comparisons.csv) · [Period-level CSV](periods.csv) · [Original periods and device readings](raw/records) · [Submission receipts](raw/attempts) · [Tracking issue](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/68)
