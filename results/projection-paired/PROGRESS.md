# H100 paired projection measurements

State: **window closed to new submissions**. Accepted 75 checkpoints, including 9/9 historical timing pairs. Complete six-width seeds: 9.
Measured paired windows: 264. Coordinated CUDA events: 187.58 min. Measured wall time: 187.59 min. In-window NVML samples: 10886.

## Fresh historical controls

| Width | Seed | Original gain | Repeat gain | Difference (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | [178](raw/records/historical-w4096-s178.json) | +1.256% | +1.386% | +0.130 |
| 6,144 | [186](raw/records/historical-w6144-s186.json) | +0.921% | +0.806% | -0.115 |
| 12,288 | [182](raw/records/historical-w12288-s182.json) | +0.535% | +0.686% | +0.150 |
| 6,144 | [187](raw/records/historical-w6144-s187.json) | +0.911% | +0.922% | +0.011 |
| 12,288 | [183](raw/records/historical-w12288-s183.json) | +0.362% | +0.344% | -0.018 |
| 4,096 | [179](raw/records/historical-w4096-s179.json) | +1.359% | +1.273% | -0.086 |
| 12,288 | [184](raw/records/historical-w12288-s184.json) | +0.536% | +0.649% | +0.113 |
| 4,096 | [180](raw/records/historical-w4096-s180.json) | +1.309% | +1.167% | -0.142 |
| 6,144 | [188](raw/records/historical-w6144-s188.json) | +1.034% | +1.067% | +0.034 |

## Common-seed fused throughput gain over the split chain

| Seed | 4,096 | 5,120 | 6,144 | 8,192 | 11,008 | 12,288 | 4,096 minus 12,288 (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4201 | [+1.215%](raw/records/paired-w4096-s4201.json) | [+0.862%](raw/records/paired-w5120-s4201.json) | [+1.079%](raw/records/paired-w6144-s4201.json) | [+0.480%](raw/records/paired-w8192-s4201.json) | [+0.818%](raw/records/paired-w11008-s4201.json) | [+0.394%](raw/records/paired-w12288-s4201.json) | +0.821 |
| 4202 | [+1.395%](raw/records/paired-w4096-s4202.json) | [+1.171%](raw/records/paired-w5120-s4202.json) | [+1.411%](raw/records/paired-w6144-s4202.json) | [+0.954%](raw/records/paired-w8192-s4202.json) | [+1.237%](raw/records/paired-w11008-s4202.json) | [+0.519%](raw/records/paired-w12288-s4202.json) | +0.876 |
| 4203 | [+1.222%](raw/records/paired-w4096-s4203.json) | [+0.834%](raw/records/paired-w5120-s4203.json) | [+0.894%](raw/records/paired-w6144-s4203.json) | [+0.348%](raw/records/paired-w8192-s4203.json) | [+0.905%](raw/records/paired-w11008-s4203.json) | [+0.551%](raw/records/paired-w12288-s4203.json) | +0.671 |
| 4204 | [+1.192%](raw/records/paired-w4096-s4204.json) | [+0.829%](raw/records/paired-w5120-s4204.json) | [+0.930%](raw/records/paired-w6144-s4204.json) | [+0.535%](raw/records/paired-w8192-s4204.json) | [+0.848%](raw/records/paired-w11008-s4204.json) | [+0.183%](raw/records/paired-w12288-s4204.json) | +1.008 |
| 4205 | [+1.501%](raw/records/paired-w4096-s4205.json) | [+1.145%](raw/records/paired-w5120-s4205.json) | [+1.299%](raw/records/paired-w6144-s4205.json) | [+0.871%](raw/records/paired-w8192-s4205.json) | [+1.199%](raw/records/paired-w11008-s4205.json) | [+0.630%](raw/records/paired-w12288-s4205.json) | +0.871 |
| 4206 | [+1.485%](raw/records/paired-w4096-s4206.json) | [+1.177%](raw/records/paired-w5120-s4206.json) | [+1.307%](raw/records/paired-w6144-s4206.json) | [+0.915%](raw/records/paired-w8192-s4206.json) | [+1.409%](raw/records/paired-w11008-s4206.json) | [+0.355%](raw/records/paired-w12288-s4206.json) | +1.130 |
| 4207 | [+1.650%](raw/records/paired-w4096-s4207.json) | [+1.202%](raw/records/paired-w5120-s4207.json) | [+1.311%](raw/records/paired-w6144-s4207.json) | [+0.813%](raw/records/paired-w8192-s4207.json) | [+1.342%](raw/records/paired-w11008-s4207.json) | [+0.624%](raw/records/paired-w12288-s4207.json) | +1.025 |
| 4208 | [+0.715%](raw/records/paired-w4096-s4208.json) | [+0.841%](raw/records/paired-w5120-s4208.json) | [+0.897%](raw/records/paired-w6144-s4208.json) | [+0.622%](raw/records/paired-w8192-s4208.json) | [+0.886%](raw/records/paired-w11008-s4208.json) | [+0.182%](raw/records/paired-w12288-s4208.json) | +0.533 |
| 4209 | [+1.172%](raw/records/paired-w4096-s4209.json) | [+0.835%](raw/records/paired-w5120-s4209.json) | [+0.866%](raw/records/paired-w6144-s4209.json) | [+0.509%](raw/records/paired-w8192-s4209.json) | [+0.890%](raw/records/paired-w11008-s4209.json) | [+0.465%](raw/records/paired-w12288-s4209.json) | +0.708 |
| 4210 | — | — | [+1.266%](raw/records/paired-w6144-s4210.json) | [+0.923%](raw/records/paired-w8192-s4210.json) | [+1.219%](raw/records/paired-w11008-s4210.json) | — | — |

Median primary contrast across complete seeds: +0.871 percentage points.

The original timing controls use six-second periods. Fresh paired timings use 48-second periods. Each group uses its own matched split and fused baselines. Diagnostic sample coverage and all device fields are available in each timing record.

[Registered plan](../../experiments/projection-paired/PLAN.md) · [Machine-readable results](summary.json) · [Paired comparisons CSV](comparisons.csv) · [Period-level CSV](periods.csv) · [Original periods and device readings](raw/records) · [Submission receipts](raw/attempts) · [Tracking issue](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/68)
