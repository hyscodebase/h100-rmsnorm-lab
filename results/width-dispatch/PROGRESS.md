# H100 width dispatch measurements

24/24 registered units completed at 32,768 BF16 rows. Latest saved measurement (UTC) `2026-11-29T06:34:05.435885+00:00`.
There were 27 submissions and 24 accepted measurements. Two early SSH submissions and the first driver check at width 4107 ended before timing.
All completed units passed the numerical, replay and memory checks.

**52.92 minutes** of sustained CUDA-event measurements, 10,834 device samples, and **8/96** phases eligible for activity estimates.
Recorded samples have median/peak GPU busy 100.0/100.0%, median/peak power 589.0/699.9 W, peak VRAM 5,078 MiB and peak temperature 55 °C. Sparse traces are retained as diagnostics. Each formal activity claim requires the phase coverage audit.

## Paired measurements

Rates are logical input plus output GB/s. Gains compare the four-row candidate with each reference from the same run.

| Seed / width | 4-row GB/s | Best 1-row GB/s | compile GB/s | vs 1-row | vs compile | Both ≥5% |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| [53 / 4102](raw/archives/driver-preflight-d42481a/checkpoints/s53-w4102.json) | 2,938.15 | 2,986.46 | 2,751.64 | -1.62% | +6.78% | no |
| [53 / 4106](raw/archives/driver-preflight-d42481a/checkpoints/s53-w4106.json) | 2,939.48 | 2,985.88 | 2,756.22 | -1.55% | +6.65% | no |
| [53 / 4107](raw/checkpoints/s53-w4107.json) | 2,610.12 | 2,331.85 | 1,872.28 | +11.93% | +39.41% | yes |
| [53 / 4108](raw/checkpoints/s53-w4108.json) | 2,953.15 | 3,011.24 | 2,880.12 | -1.93% | +2.54% | no |
| [53 / 4109](raw/checkpoints/s53-w4109.json) | 2,610.22 | 2,330.70 | 1,872.20 | +11.99% | +39.42% | yes |
| [53 / 4111](raw/checkpoints/s53-w4111.json) | 2,609.68 | 2,333.01 | 1,874.12 | +11.86% | +39.25% | yes |
| [53 / 4113](raw/checkpoints/s53-w4113.json) | 2,610.53 | 2,334.74 | 1,874.50 | +11.81% | +39.27% | yes |
| [53 / 4116](raw/checkpoints/s53-w4116.json) | 2,951.46 | 3,011.20 | 2,883.31 | -1.98% | +2.36% | no |
| [54 / 4102](raw/checkpoints/s54-w4102.json) | 2,938.21 | 2,986.24 | 2,752.79 | -1.61% | +6.74% | no |
| [54 / 4106](raw/checkpoints/s54-w4106.json) | 2,938.18 | 2,987.20 | 2,753.95 | -1.64% | +6.69% | no |
| [54 / 4107](raw/checkpoints/s54-w4107.json) | 2,610.27 | 2,329.15 | 1,871.14 | +12.07% | +39.50% | yes |
| [54 / 4108](raw/checkpoints/s54-w4108.json) | 2,952.83 | 3,012.03 | 2,878.97 | -1.97% | +2.57% | no |
| [54 / 4109](raw/checkpoints/s54-w4109.json) | 2,609.55 | 2,332.98 | 1,871.72 | +11.85% | +39.42% | yes |
| [54 / 4111](raw/checkpoints/s54-w4111.json) | 2,609.31 | 2,331.48 | 1,873.98 | +11.92% | +39.24% | yes |
| [54 / 4113](raw/checkpoints/s54-w4113.json) | 2,608.42 | 2,334.85 | 1,874.15 | +11.72% | +39.18% | yes |
| [54 / 4116](raw/checkpoints/s54-w4116.json) | 2,951.46 | 3,014.97 | 2,881.53 | -2.11% | +2.43% | no |
| [55 / 4102](raw/checkpoints/s55-w4102.json) | 2,933.32 | 2,986.84 | 2,753.68 | -1.79% | +6.52% | no |
| [55 / 4106](raw/checkpoints/s55-w4106.json) | 2,936.84 | 2,986.56 | 2,754.16 | -1.66% | +6.63% | no |
| [55 / 4107](raw/checkpoints/s55-w4107.json) | 2,611.05 | 2,331.96 | 1,871.14 | +11.97% | +39.54% | yes |
| [55 / 4108](raw/checkpoints/s55-w4108.json) | 2,953.17 | 3,013.19 | 2,877.35 | -1.99% | +2.63% | no |
| [55 / 4109](raw/checkpoints/s55-w4109.json) | 2,610.16 | 2,332.74 | 1,870.47 | +11.89% | +39.55% | yes |
| [55 / 4111](raw/checkpoints/s55-w4111.json) | 2,609.20 | 2,334.19 | 1,871.74 | +11.78% | +39.40% | yes |
| [55 / 4113](raw/checkpoints/s55-w4113.json) | 2,609.03 | 2,334.59 | 1,873.88 | +11.76% | +39.23% | yes |
| [55 / 4116](raw/checkpoints/s55-w4116.json) | 2,952.12 | 3,015.87 | 2,882.32 | -2.11% | +2.42% | no |

## Decision

Widths clearing both references in all three seeds: 4107, 4109, 4111, 4113.
Registered odd/even split reproduced on these eight widths: True.

## Evidence

Accepted units by benchmark revision: `d42481aef66b` (2), `2a38f189c879` (22).
The first width-4107 attempt stopped before any measured work. Its original archive and the resumed measurement have separate source and run identities.
[Plan](../../experiments/width-dispatch/PLAN.md) · [Continuation and attempt rules](../../experiments/width-dispatch/RESUME.md) · [Original preflight failure](raw/archives/driver-preflight-d42481a/checkpoints/s53-w4107.json) · [Current audit](raw/partial-audit.json) · [PR #67](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/67)
