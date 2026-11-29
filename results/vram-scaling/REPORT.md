# Batch size, VRAM residency and fused RMSNorm on one H100

The November 29 follow-up is closed. 41 checkpoints have closed receipts. There are 32 valid scaled timing cases and 5 complete six-condition seeds.

## Continuation of the earlier comparison

The original nine-seed median difference between widths 4096 and 12288 was +0.871 pp. Across the 10 complete seeds now available it is +0.866 pp with 10 positive contrasts. Seed 4210 spans the two collection windows.

## Scaled projection throughput

Rates and relative gains below are medians across the available independent timing seeds for each shape. VRAM percentage is the median of the per-case in-period NVML medians. Active tensor bytes cover both inputs, intermediates, outputs and weights. The retained four-output correctness references are separate device allocations.

| Rows | Output width | Seeds | Split, M rows/s | Fused, M rows/s | Gain | Positive / ≥1% | Active tensors GiB | Reference GiB | NVML residency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4,096 | 5 | 7.906 | 8.004 | +1.237% | 5 / 5 | 6.06 | 4.00 | 15.50% |
| 1,536 | 4,096 | 6 | 8.533 | 8.805 | +5.396% | 4 / 4 | 18.06 | 12.00 | 42.50% |
| 3,328 | 4,096 | 5 | 8.749 | 8.904 | +1.780% | 5 / 5 | 39.06 | 26.00 | 89.74% |
| 512 | 12,288 | 5 | 4.411 | 4.434 | +0.428% | 5 / 0 | 8.13 | 6.00 | 22.80% |
| 1,536 | 12,288 | 5 | 4.657 | 4.713 | +1.210% | 3 / 3 | 24.13 | 18.00 | 64.24% |
| 2,048 | 12,288 | 6 | 4.799 | 4.822 | +0.452% | 3 / 3 | 32.13 | 24.00 | 84.95% |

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
| 4,096 | 5 | +0.597 | +0.388 to +0.786 | +11.24% | +10.60% |
| 12,288 | 5 | +0.894 | -1.708 to +6.673 | +9.90% | +8.90% |

The final two columns give descriptive, within-seed changes in absolute rows/s. Increasing rows changes the matrix dimensions, graph work and memory residency together.

## Resource observations

The union of remote checkpoint intervals covers 111.27 minutes. The 140 coordinated CUDA periods total 61.88 minutes. Their 3,637 observed sensor samples give median GPU activity 100.0%, median power 698.5 W and peak VRAM 71.48 GiB. Peak sampled power was 725.2 W and peak temperature was 58 °C.

Setup, validation and host transfers are included in process wall time. Qualification-only samples have their own markers in the export. The hourly table splits process intervals at the boundary, assigns a whole CUDA period to its finish hour, and bins each sensor sample by its timestamp. The 24-second scaling protocol and the matched 48-second continuation are recorded separately in the unit table.

[Protocol](../../experiments/vram-scaling/PLAN.md) · [Source pin](source-pin.json) · [Units and hashes](units.csv) · [Backend periods](periods.csv) · [Device samples](device-samples.csv) · [Hourly device use](hours.csv) · [Machine-readable summary](summary.json)

In the descriptive order check, 25/32 scaled cases favored fusion in both orders and 3 favored split in both. 4 cases changed sign or included a zero. Each case still contributes one preregistered gain. [Per-order throughput](orders.csv)

The before/after NVML snapshots found zero active compute processes at both boundaries of 38/38 checkpoints with process-count observations.

The primary queue closed with 47.1 seconds available. The optional final qualification needed an estimated 93.0 seconds. Its ledger records 0 submission(s). [Closing decision](terminal.json)

At 2026-11-29T12:38:00Z the shared per-user GPU lock was free. The post-window device query reported 3% GPU activity and 1 MiB in use. [Closing device observation](closure.json)

[Download and verify the frozen evidence ZIP](session-data.zip) · [Cumulative Korean portfolio PDF](../../output/pdf/H100_RMSNorm_연구누적기록.pdf)

The next unmeasured primary cell in the recorded rotation is seed 6106, 512 rows and output width 4,096.

## Reproduce or resume

On a checkout with the historical commits, rebuild the tables with `python3 experiments/vram-scaling/report.py` during collection and add `--closed` after the cutoff. The closing ZIP can be checked offline by extracting it and running `python3 -I verify.py`.

Inside its registered window the finite GPU supervisor accepts `python3 experiments/vram-scaling/session.py --pause` and `--resume`. A pause takes effect between checkpoints. A resume validates completed receipts and continues at the first missing cell.
