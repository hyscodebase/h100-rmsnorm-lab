# Same-input H100 repeat across two dates

The November 30 campaign is collecting. 27/30 registered timing cases and 6/6 fresh numerical qualifications have closed receipts. 4/5 seeds have all six repeated shapes.

Each pair compares the same seed, immutable inputs, weights, residual kernel binaries, backend order and four 24-second periods with its November 29 measurement. Every accepted timing case passed the four-output checks before and after timing. These are paired observations across dates on one H100.

| Rows | Output width | Pairs | Original median gain | Repeat median gain | Median paired change, pp | Paired change range, pp | Same gain sign |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 4/5 | +1.232% | +1.086% | -0.118 | -0.198 to +0.162 | 4/4 |
| 512 | 12,288 | 5/5 | +0.428% | +0.212% | -0.173 | -0.401 to -0.079 | 5/5 |
| 1,536 | 4,096 | 5/5 | +5.739% | -0.648% | +2.657 | -14.971 to +7.740 | 3/5 |
| 1,536 | 12,288 | 4/5 | -0.368% | +6.552% | +6.513 | -5.322 to +15.718 | 1/4 |
| 3,328 | 4,096 | 4/5 | +1.741% | +1.479% | -0.224 | -0.609 to +0.077 | 4/4 |
| 2,048 | 12,288 | 5/5 | +1.322% | +3.025% | +3.334 | -4.020 to +4.099 | 3/5 |

Original and repeated medians in the table use the same completed pairs. The change column is the median of individual paired gain changes. The repeated seeds retain their original identities.

[Every paired throughput and gain](matched.csv) · [Both backend orders](orders.csv) · [Within-width high-minus-low comparisons](contrasts.csv)

3 timing cells remain uncompleted. The machine-readable summary lists their keys. Completed four-period cases alone enter the comparison.

## Exploratory wall and CUDA-event timing

This post-hoc CPU analysis compares two recorded clocks for every accepted case. For each backend, the event rate is the median of the two measured-period values normalized rows divided by coordinated CUDA-event seconds. Event gain is 100 × (fused event rate / split event rate − 1). The registered results above use the recorded period wall rates.

| Rows | Output width | Pairs | Original wall gain | Repeat wall gain | Original event gain | Repeat event gain |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 4 | +1.232% | +1.086% | +1.232% | +1.086% |
| 512 | 12,288 | 5 | +0.428% | +0.212% | +0.428% | +0.212% |
| 1,536 | 4,096 | 5 | +5.739% | -0.648% | +1.298% | +1.941% |
| 1,536 | 12,288 | 4 | -0.368% | +6.552% | +1.514% | +1.489% |
| 3,328 | 4,096 | 4 | +1.741% | +1.479% | +1.740% | +1.479% |
| 2,048 | 12,288 | 5 | +1.322% | +3.025% | +1.322% | +1.268% |

The diagnostic CSV also sums wall seconds minus event seconds across the two measured periods per backend and records the largest individual burst difference. Warm-up periods are excluded. A coordinated event interval spans all eight streams once. The shape summary preserves each diagnostic's median and range. Attribution of elapsed differences requires additional instrumentation. [Per-case wall/event diagnostics](wall-event.csv)

The new checkpoint intervals cover 85.26 minutes. 108 completed throughput periods contain 43.39 CUDA-event minutes and 44.54 period wall minutes.

2,549 in-period NVML observations have median GPU activity 100.0%, median power 698.5 W, peak power 714.8 W, peak resident memory 71.48 GiB and peak temperature 61 °C. The largest boundary-inclusive query gap in any completed period is 5.209 seconds. These summaries describe the observed samples. Each period retains its sample count and query-gap audit.

Across qualification and timing observations, 3,098 of 3,236 scheduled NVML slots were sampled and 138 were missed. The summary records the observed count for every in-period metric. Original slots, including query errors and missing field values, remain in the raw records.

The fused-gain sign agrees across dates in 39/54 matched backend orders. The per-order table preserves both absolute rates.

The high-minus-low comparisons jointly change matrix size, graph work and memory residency. They describe the six registered synthetic shapes and the recorded H100 software stack. This study supplies matched repeats of five existing seeds.

[Registered protocol](../../experiments/cross-day-repeat/PLAN.md) · [Issue #72](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/72) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [Periods and coverage](periods.csv) · [Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild the current report by running python3 experiments/cross-day-repeat/report.py. At collection closure add --closed. Check an exported snapshot with python3 experiments/cross-day-repeat/report.py --verify. Verification checks the frozen sources, historical bytes, numerical evidence, matched fingerprints, closing receipts, timing order and exported tables on CPU.
