# Same-input H100 repeat across two dates

The November 30 campaign is collecting. 6/30 registered timing cases and 6/6 fresh numerical qualifications have closed receipts. 1/5 seeds have all six repeated shapes.

Each pair compares the same seed, immutable inputs, weights, residual kernel binaries, backend order and four 24-second periods with its November 29 measurement. Every accepted timing case passed the four-output checks before and after timing. These are paired observations across dates on one H100.

| Rows | Output width | Pairs | Original median gain | Repeat median gain | Median paired change, pp | Paired change range, pp | Same gain sign |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 1/5 | +1.227% | +1.119% | -0.108 | -0.108 to -0.108 | 1/1 |
| 512 | 12,288 | 1/5 | +0.428% | +0.174% | -0.254 | -0.254 to -0.254 | 1/1 |
| 1,536 | 4,096 | 1/5 | +5.739% | -9.231% | -14.971 | -14.971 to -14.971 | 0/1 |
| 1,536 | 12,288 | 1/5 | -5.596% | +10.121% | +15.718 | +15.718 to +15.718 | 0/1 |
| 3,328 | 4,096 | 1/5 | +1.702% | +1.093% | -0.609 | -0.609 to -0.609 | 1/1 |
| 2,048 | 12,288 | 1/5 | +1.322% | +5.319% | +3.997 | +3.997 to +3.997 | 1/1 |

Original and repeated medians in the table use the same completed pairs. The change column is the median of individual paired gain changes. The repeated seeds retain their original identities.

[Every paired throughput and gain](matched.csv) · [Both backend orders](orders.csv) · [Within-width high-minus-low comparisons](contrasts.csv)

24 timing cells remain uncompleted. The machine-readable summary lists their keys. Completed four-period cases alone enter the comparison.

The new checkpoint intervals cover 23.66 minutes. 24 completed throughput periods contain 9.72 CUDA-event minutes and 9.90 period wall minutes.

567 in-period NVML observations have median GPU activity 100.0%, median power 698.5 W, peak power 703.9 W, peak resident memory 71.48 GiB and peak temperature 61 °C. The largest boundary-inclusive query gap in any completed period is 2.675 seconds. These summaries describe the observed samples. Each period retains its sample count and query-gap audit.

Across qualification and timing observations, 904 of 950 scheduled NVML slots were sampled and 46 were missed. The summary records the observed count for every in-period metric. Original slots, including query errors and missing field values, remain in the raw records.

The fused-gain sign agrees across dates in 9/12 matched backend orders. The per-order table preserves both absolute rates.

The high-minus-low comparisons jointly change matrix size, graph work and memory residency. They describe the six registered synthetic shapes and the recorded H100 software stack. This study supplies matched repeats of five existing seeds.

[Registered protocol](../../experiments/cross-day-repeat/PLAN.md) · [Issue #72](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/72) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [Periods and coverage](periods.csv) · [Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild the current report by running python3 experiments/cross-day-repeat/report.py. At collection closure add --closed. Check an exported snapshot with python3 experiments/cross-day-repeat/report.py --verify. Verification checks the frozen sources, historical bytes, numerical evidence, matched fingerprints, closing receipts, timing order and exported tables on CPU.
