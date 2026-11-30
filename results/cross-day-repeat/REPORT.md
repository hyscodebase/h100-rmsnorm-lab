# Same-input H100 repeat across two dates

The November 30 campaign is collecting. 0/30 registered timing cases and 5/6 fresh numerical qualifications have closed receipts. 0/5 seeds have all six repeated shapes.

Each pair compares the same seed, immutable inputs, weights, residual kernel binaries, backend order and four 24-second periods with its November 29 measurement. Every accepted timing case passed the four-output checks before and after timing. These are paired observations across dates on one H100.

| Rows | Output width | Pairs | Original median gain | Repeat median gain | Median paired change, pp | Paired change range, pp | Same gain sign |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 0/5 | —% | —% | — | — to — | 0/0 |
| 512 | 12,288 | 0/5 | —% | —% | — | — to — | 0/0 |
| 1,536 | 4,096 | 0/5 | —% | —% | — | — to — | 0/0 |
| 1,536 | 12,288 | 0/5 | —% | —% | — | — to — | 0/0 |
| 3,328 | 4,096 | 0/5 | —% | —% | — | — to — | 0/0 |
| 2,048 | 12,288 | 0/5 | —% | —% | — | — to — | 0/0 |

Original and repeated medians in the table use the same completed pairs. The change column is the median of individual paired gain changes. The repeated seeds retain their original identities.

[Every paired throughput and gain](matched.csv) · [Both backend orders](orders.csv) · [Within-width high-minus-low comparisons](contrasts.csv)

30 timing cells remain uncompleted. The machine-readable summary lists their keys. Completed four-period cases alone enter the comparison.

The new checkpoint intervals cover 4.44 minutes. 0 completed throughput periods contain 0.00 CUDA-event minutes and 0.00 period wall minutes.

0 in-period NVML observations have median GPU activity —%, median power — W, peak power — W, peak resident memory — GiB and peak temperature — °C. The largest boundary-inclusive query gap in any completed period is — seconds. These summaries describe the observed samples. Each period retains its sample count and query-gap audit.

Across qualification and timing observations, 210 of 216 scheduled NVML slots were sampled and 6 were missed. The summary records the observed count for every in-period metric. Original slots, including query errors and missing field values, remain in the raw records.

The fused-gain sign agrees across dates in 0/0 matched backend orders. The per-order table preserves both absolute rates.

The high-minus-low comparisons jointly change matrix size, graph work and memory residency. They describe the six registered synthetic shapes and the recorded H100 software stack. This study supplies matched repeats of five existing seeds.

[Registered protocol](../../experiments/cross-day-repeat/PLAN.md) · [Issue #72](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/72) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [Periods and coverage](periods.csv) · [Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild the current report by running python3 experiments/cross-day-repeat/report.py. At collection closure add --closed. Check an exported snapshot with python3 experiments/cross-day-repeat/report.py --verify. Verification checks the frozen sources, historical bytes, numerical evidence, matched fingerprints, closing receipts, timing order and exported tables on CPU.
