# H100 session, November 29, 2026

Final snapshot for 14:29:27–19:29:27 KST. 93 accepted benchmark processes have a byte-matched closing receipt. Their recorded process intervals cover 274.64 minutes. The measured throughput periods account for 227.27 CUDA-event minutes.

## Collected data

| Collection | Accepted units |
|---|---:|
| New width-dispatch checkpoints | 18 |
| Numerical qualifications on archived benchmark sources | 3 |
| Matched reruns of archived timing cases | 9 |
| Numerical qualifications for common-seed measurements | 6 |
| New common-seed width measurements | 57 |
| Late repeats of an earlier same-day control | 0 |

## Matched comparisons

| Output width | Matched cases | Original median gain | Repeat median gain | Median paired change |
|---:|---:|---:|---:|---:|
| 4,096 | 3 | +1.309% | +1.273% | -0.086 pp |
| 6,144 | 3 | +0.921% | +0.922% | +0.011 pp |
| 12,288 | 3 | +0.535% | +0.649% | +0.113 pp |

The gain compares fused residual RMSNorm with the tuned split backend within each process. The historical repeats match inputs, kernel binaries, backend order and in-process NVML. The archived runs also used an auxiliary external device sampler. Date-to-date differences describe repeatability under these recorded conditions.

| Output width | Fresh seeds measured | Median fused gain | Seeds at or above 1% |
|---:|---:|---:|---:|
| 4,096 | 9 | +1.222% | 8/9 |
| 5,120 | 9 | +0.862% | 4/9 |
| 6,144 | 10 | +1.173% | 6/10 |
| 8,192 | 10 | +0.717% | 0/10 |
| 11,008 | 10 | +1.052% | 5/10 |
| 12,288 | 9 | +0.465% | 0/9 |

9 complete six-width seeds contribute to the registered primary contrast. Median gain at 4,096 minus gain at 12,288 is +0.871 pp. 9/9 contrasts are positive. The registered directional decision requires at least three complete seeds.

By actual benchmark start time, 36 measurements in the first 6 complete seeds covered 36/36 distinct width/position combinations. Their 30 within-seed transitions covered 30/30 possible ordered pairs of consecutive widths.

In a descriptive order check, 56/57 fresh width/seed cases had higher fused throughput in both individual backend orders. Each case contributes two orders and one registered gain. [Per-round rates, order and gains](order-check.csv)

The primary worker exited with 117.0 seconds remaining. A new terminal control required 125 seconds, so the queue closed with 0 submissions. [Closure record](bookend/closure.json)

## Observed device usage

| Time (KST) | Completed units | Benchmark wall min | Timed CUDA min | In-period samples | Median GPU busy | Median / peak power W | Peak VRAM MiB | Peak °C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 14:29:27–15:29:27 | 28 | 53.16 | 39.65 | 7,636 | 100.0 | 589.6 / 703.5 | 18,597 | 55 |
| 15:29:27–16:29:27 | 20 | 55.10 | 44.94 | 3,190 | 100.0 | 698.4 / 703.4 | 18,597 | 58 |
| 16:29:27–17:29:27 | 15 | 56.11 | 48.35 | 2,786 | 100.0 | 698.8 / 702.0 | 18,597 | 58 |
| 17:29:27–18:29:27 | 15 | 56.09 | 47.60 | 2,793 | 100.0 | 698.7 / 705.5 | 18,597 | 58 |
| 18:29:27–19:29:27 | 15 | 54.17 | 46.73 | 2,682 | 100.0 | 698.7 / 702.2 | 18,597 | 58 |
| Session | 93 | 274.64 | 227.27 | 19,087 | 100.0 | 697.8 / 705.5 | 18,597 | 58 |

Benchmark wall time is the union of accepted remote process intervals, split at each hour boundary. It includes initialization and numerical checks. Each timed CUDA period belongs to the hour in which it finished. Projection periods count a coordinated eight-stream event once. Warm-ups, width pilots and setup are excluded from timed CUDA minutes. Width latency CUDA events are provided separately per unit. Original archived runs contribute no device time to this session.

8/72 new width-dispatch phases passed the preregistered activity-coverage check. Device statistics pool in-period nvidia-smi width queries and NVML projection slots at their observed times. Their sampling rates differ. Percent busy and power summarize those samples only.

[Per-unit audit and SHA-256](session-units.csv) · [Hourly sources and metrics](session-hours.csv) · [Absolute throughput and paired gains](comparisons.csv) · [Backend periods](periods.csv) · [Width-dispatch evidence](https://github.com/hyscodebase/h100-rmsnorm-lab/blob/c22e8d6a76dcfc3c2c1c723e96b6f373ac821105/results/width-dispatch/PROGRESS.md) · [Cumulative Korean portfolio PDF](../../output/pdf/H100_RMSNorm_연구누적기록.pdf) · [Download both comparison datasets, sources and original device samples](session-data.zip)

Rebuild on CPU from this checkout with the width history available locally.

~~~sh
python3 experiments/projection-paired/session_report.py --width-revision c22e8d6a76dcfc3c2c1c723e96b6f373ac821105 --as-of 2026-11-29T10:29:27+00:00
~~~

The PDF uses Matplotlib, pypdf and Noto Sans KR. Its last three pages contain this comparison and the hourly data.

~~~sh
python3 experiments/projection-paired/session_pdf.py --width-revision c22e8d6a76dcfc3c2c1c723e96b6f373ac821105
~~~
