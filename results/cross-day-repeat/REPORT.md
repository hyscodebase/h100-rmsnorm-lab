# Same-input H100 repeat across two dates

The November 30 campaign is collecting. 21/30 registered timing cases and 6/6 fresh numerical qualifications have closed receipts. 3/5 seeds have all six repeated shapes.

Each pair compares the same seed, immutable inputs, weights, residual kernel binaries, backend order and four 24-second periods with its November 29 measurement. Every accepted timing case passed the four-output checks before and after timing. These are paired observations across dates on one H100.

| Rows | Output width | Pairs | Original median gain | Repeat median gain | Median paired change, pp | Paired change range, pp | Same gain sign |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 3/5 | +1.227% | +1.054% | -0.129 | -0.198 to -0.108 | 3/3 |
| 512 | 12,288 | 4/5 | +0.424% | +0.193% | -0.207 | -0.401 to -0.079 | 4/4 |
| 1,536 | 4,096 | 4/5 | +5.396% | -1.585% | -2.458 | -14.971 to +7.582 | 2/4 |
| 1,536 | 12,288 | 3/5 | -3.799% | +9.494% | +7.410 | +5.616 to +15.718 | 1/3 |
| 3,328 | 4,096 | 4/5 | +1.741% | +1.479% | -0.224 | -0.609 to +0.077 | 4/4 |
| 2,048 | 12,288 | 3/5 | +1.322% | +3.249% | +3.997 | -4.020 to +4.099 | 2/3 |

Original and repeated medians in the table use the same completed pairs. The change column is the median of individual paired gain changes. The repeated seeds retain their original identities.

[Every paired throughput and gain](matched.csv) · [Both backend orders](orders.csv) · [Within-width high-minus-low comparisons](contrasts.csv)

9 timing cells remain uncompleted. The machine-readable summary lists their keys. Completed four-period cases alone enter the comparison.

## Exploratory wall and CUDA-event timing

This post-hoc CPU analysis compares two recorded clocks for every accepted case. For each backend, the event rate is the median of the two measured-period values normalized rows divided by coordinated CUDA-event seconds. Event gain is 100 × (fused event rate / split event rate − 1). The registered results above use the recorded period wall rates.

| Rows | Output width | Pairs | Original wall gain | Repeat wall gain | Original event gain | Repeat event gain |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 3 | +1.227% | +1.054% | +1.227% | +1.053% |
| 512 | 12,288 | 4 | +0.424% | +0.193% | +0.424% | +0.193% |
| 1,536 | 4,096 | 4 | +5.396% | -1.585% | +1.282% | +1.803% |
| 1,536 | 12,288 | 3 | -3.799% | +9.494% | +1.449% | +1.427% |
| 3,328 | 4,096 | 4 | +1.741% | +1.479% | +1.740% | +1.479% |
| 2,048 | 12,288 | 3 | +1.322% | +3.249% | +1.198% | +1.200% |

The diagnostic CSV also sums wall seconds minus event seconds across the two measured periods per backend and records the largest individual burst difference. Warm-up periods are excluded. A coordinated event interval spans all eight streams once. The shape summary preserves each diagnostic's median and range. Attribution of elapsed differences requires additional instrumentation. [Per-case wall/event diagnostics](wall-event.csv)

The new checkpoint intervals cover 68.58 minutes. 84 completed throughput periods contain 33.75 CUDA-event minutes and 34.63 period wall minutes.

1,979 in-period NVML observations have median GPU activity 100.0%, median power 698.5 W, peak power 714.8 W, peak resident memory 71.48 GiB and peak temperature 61 °C. The largest boundary-inclusive query gap in any completed period is 5.209 seconds. These summaries describe the observed samples. Each period retains its sample count and query-gap audit.

Across qualification and timing observations, 2,463 of 2,580 scheduled NVML slots were sampled and 117 were missed. The summary records the observed count for every in-period metric. Original slots, including query errors and missing field values, remain in the raw records.

The fused-gain sign agrees across dates in 31/42 matched backend orders. The per-order table preserves both absolute rates.

The high-minus-low comparisons jointly change matrix size, graph work and memory residency. They describe the six registered synthetic shapes and the recorded H100 software stack. This study supplies matched repeats of five existing seeds.

[Registered protocol](../../experiments/cross-day-repeat/PLAN.md) · [Issue #72](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/72) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [Periods and coverage](periods.csv) · [Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild the current report by running python3 experiments/cross-day-repeat/report.py. At collection closure add --closed. Check an exported snapshot with python3 experiments/cross-day-repeat/report.py --verify. Verification checks the frozen sources, historical bytes, numerical evidence, matched fingerprints, closing receipts, timing order and exported tables on CPU.
