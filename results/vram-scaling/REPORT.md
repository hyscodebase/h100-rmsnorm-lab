# Batch size, VRAM residency and fused RMSNorm on one H100

The November 29 follow-up is collecting. 27 checkpoints have closed receipts. There are 18 valid scaled timing cases and 3 complete six-condition seeds.

## Continuation of the earlier comparison

The original nine-seed median difference between widths 4096 and 12288 was +0.871 pp. Across the 10 complete seeds now available it is +0.866 pp with 10 positive contrasts. Seed 4210 spans the two collection windows.

## Scaled projection throughput

Rates and relative gains below are medians across the available independent timing seeds for each shape. VRAM percentage is the median of the per-case in-period NVML medians. Active tensor bytes cover both inputs, intermediates, outputs and weights. The retained four-output correctness references are separate device allocations.

| Rows | Output width | Seeds | Split, M rows/s | Fused, M rows/s | Gain | Positive / ≥1% | Active tensors GiB | Reference GiB | NVML residency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 3 | 7.906 | 8.004 | +1.227% | 3 / 3 | 6.06 | 4.00 | 15.50% |
| 1,536 | 4,096 | 3 | 8.340 | 8.783 | +5.739% | 2 / 2 | 18.06 | 12.00 | 42.50% |
| 3,328 | 4,096 | 3 | 8.752 | 8.901 | +1.702% | 3 / 3 | 39.06 | 26.00 | 89.74% |
| 512 | 12,288 | 3 | 4.416 | 4.435 | +0.419% | 3 / 0 | 8.13 | 6.00 | 22.80% |
| 1,536 | 12,288 | 3 | 4.658 | 4.569 | -3.799% | 1 / 1 | 24.13 | 18.00 | 64.24% |
| 2,048 | 12,288 | 3 | 4.815 | 4.865 | +1.322% | 2 / 2 | 32.13 | 24.00 | 84.95% |

### Device memory calibration

| Output width | Rows | Observed peak GiB | Device capacity used |
|---:|---:|---:|---:|
| 4,096 | 512 | 12.35 | 15.50% |
| 4,096 | 1,536 | 33.85 | 42.50% |
| 4,096 | 3,328 | 71.48 | 89.74% |
| 12,288 | 512 | 18.16 | 22.80% |
| 12,288 | 1,536 | 51.16 | 64.24% |
| 12,288 | 2,048 | 67.66 | 84.95% |

The primary high shapes were selected by the registered 128-row grid rule.
The selected 2,048-row qualification at width 12,288 reached 84.95% of reported capacity, outside the calibration band of 85–93%.

### Matched change at high versus baseline rows

| Width | Low/high pairs | Median fusion gain change (pp) | Range (pp) | Fused rows/s change | Split rows/s change |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 3 | +0.475 | +0.388 to +0.597 | +11.24% | +10.72% |
| 12,288 | 3 | +0.894 | -1.269 to +6.673 | +9.90% | +9.02% |

The final two columns give descriptive, within-seed changes in absolute rows/s. Increasing rows changes the matrix dimensions, graph work and memory residency together.

## Resource observations

The union of remote checkpoint intervals covers 69.24 minutes. The 84 coordinated CUDA periods total 38.93 minutes. Their 2,285 observed sensor samples give median GPU activity 100.0%, median power 698.5 W and peak VRAM 71.48 GiB. Peak sampled power was 709.0 W and peak temperature was 58 °C.

Setup, validation and host transfers are included in process wall time. Qualification-only samples have their own markers in the export. The hourly table splits process intervals at the boundary, assigns a whole CUDA period to its finish hour, and bins each sensor sample by its timestamp. The 24-second scaling protocol and the matched 48-second continuation are recorded separately in the unit table.

[Protocol](../../experiments/vram-scaling/PLAN.md) · [Source pin](source-pin.json) · [Units and hashes](units.csv) · [Backend periods](periods.csv) · [Device samples](device-samples.csv) · [Hourly device use](hours.csv) · [Machine-readable summary](summary.json)

In the descriptive order check, 14/18 scaled cases favored fusion in both orders and 2 favored split in both. 2 cases changed sign or included a zero. Each case still contributes one preregistered gain. [Per-order throughput](orders.csv)

The before/after NVML snapshots found zero active compute processes at both boundaries of 24/24 checkpoints with process-count observations.

## Reproduce or resume

On a checkout with the historical commits, rebuild the tables with `python3 experiments/vram-scaling/report.py` during collection and add `--closed` after the cutoff. The closing ZIP can be checked offline by extracting it and running `python3 -I verify.py`.

Inside its registered window the finite GPU supervisor accepts `python3 experiments/vram-scaling/session.py --pause` and `--resume`. A pause takes effect between checkpoints. A resume validates completed receipts and continues at the first missing cell.
