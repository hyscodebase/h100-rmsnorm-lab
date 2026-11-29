# Batch size, VRAM residency and fused RMSNorm on one H100

The November 29 follow-up is collecting. 15 checkpoints have closed receipts. There are 6 valid scaled timing cases and 1 complete six-condition seeds.

## Continuation of the earlier comparison

The original nine-seed median difference between widths 4096 and 12288 was +0.871 pp. Across the 10 complete seeds now available it is +0.866 pp with 10 positive contrasts. Seed 4210 spans the two collection windows.

## Scaled projection throughput

Rates and relative gains below are medians across the available independent timing seeds for each shape. VRAM percentage is the median of the per-case in-period NVML medians. Active tensor bytes cover both inputs, intermediates, outputs and weights. The retained four-output correctness references are separate device allocations.

| Rows | Output width | Seeds | Split, M rows/s | Fused, M rows/s | Gain | Positive / ≥1% | Active tensors GiB | Reference GiB | NVML residency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 1 | 7.905 | 8.002 | +1.227% | 1 / 1 | 6.06 | 4.00 | 15.50% |
| 1,536 | 4,096 | 1 | 8.306 | 8.783 | +5.739% | 1 / 1 | 18.06 | 12.00 | 42.50% |
| 3,328 | 4,096 | 1 | 8.752 | 8.901 | +1.702% | 1 / 1 | 39.06 | 26.00 | 89.74% |
| 512 | 12,288 | 1 | 4.417 | 4.436 | +0.428% | 1 / 0 | 8.13 | 6.00 | 22.80% |
| 1,536 | 12,288 | 1 | 4.658 | 4.397 | -5.596% | 0 / 0 | 24.13 | 18.00 | 64.24% |
| 2,048 | 12,288 | 1 | 4.815 | 4.879 | +1.322% | 1 / 1 | 32.13 | 24.00 | 84.95% |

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

| Width | Complete low/high pairs | Median gain change (pp) | Range (pp) |
|---:|---:|---:|---:|
| 4,096 | 1 | +0.475 | +0.475 to +0.475 |
| 12,288 | 1 | +0.894 | +0.894 to +0.894 |

## Resource observations

The union of remote checkpoint intervals covers 34.31 minutes. The 36 coordinated CUDA periods total 19.39 minutes. Their 1,136 observed sensor samples give median GPU activity 100.0%, median power 698.6 W and peak VRAM 71.48 GiB. Peak sampled power was 708.7 W and peak temperature was 58 °C.

Setup, validation and host transfers are included in process wall time. Qualification-only samples have their own markers in the export. The 24-second scaling protocol and the matched 48-second continuation are recorded separately in the unit table.

[Protocol](../../experiments/vram-scaling/PLAN.md) · [Source pin](source-pin.json) · [Units and hashes](units.csv) · [Backend periods](periods.csv) · [Device samples](device-samples.csv) · [Hourly device use](hours.csv) · [Machine-readable summary](summary.json)

In the descriptive order check, 5/6 scaled cases favored fusion in both orders and 0 favored split in both. 1 cases changed sign or included a zero. Each case still contributes one preregistered gain. [Per-order throughput](orders.csv)

The before/after NVML snapshots found zero active compute processes at both boundaries of 12/12 checkpoints with process-count observations.
