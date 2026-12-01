# Two-physical candidate versus current-C reset-plus-normalization pipeline

State: **collecting**. Closed pilot: 1/1; accepted successful held-out units: 4/18; admitted periods: 16/72.

A is the unchanged current C extension; B is the qualified two-physical-warp late-rounding candidate. The workload is a reset-plus-normalization composite, with four full output pools totaling 72 GiB and 1,152 reset/norm pairs per graph. This is not isolated operator latency or measured DRAM bandwidth.

Audit scope: all. Within each seed, every active slot receives the same deterministic Gaussian BF16 X/R sources and shared random BF16 weight before each normalization. Pool size changes buffer-address reuse in this synthetic repeated-source workload; it is not a production-engine or serving-distribution result.

The direct comparison is the two-physical-warp candidate versus current C; differences from a separate earlier study cannot be attributed solely to warp count.

Pilot samples calibrate one fixed held-out work count and are reported separately. Paired rates use the median of two actual period calls/s per backend, then B/A within each seed and pool. Partial coverage leaves decisions pending. A chosen engineering criterion requires both wall and CUDA-event ratios >=1.05 in all six seeds, exact outputs, complete period NVML observations and frozen headroom. No confidence intervals or independent-sample claim are made.

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1/6 | 0.9733 [0.9733, 0.9733] | 0.9731 [0.9731, 0.9731] | 0/6 |
| 64 | 2/6 | 0.9500 [0.9496, 0.9504] | 0.9499 [0.9495, 0.9503] | 0/6 |
| 1152 | 1/6 | 0.9501 [0.9501, 0.9501] | 0.9499 [0.9499, 0.9499] | 0/6 |

The table uses only closed observed seed pairs; n<6 is partial coverage. Brackets show the observed seed minimum and maximum, not an uncertainty interval. Complete telemetry counts require complete coverage in all four measured periods of that unit.

- Pool 1: pending coverage.
- Pool 64: pending coverage.
- Pool 1152: pending coverage.

NVML samples cover their measured periods only; polling gaps, partial/unavailable observations and failed transports remain in raw evidence. Period event seconds are summed measured intervals, not the prospective duration estimate. Source verification compares local bytes against preserved pins; publication Git objects are not re-fetched or rechecked by this offline program.
