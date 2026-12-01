# Four-physical candidate versus current-C reset-plus-normalization pipeline

State: **collecting**. Closed pilot: 1/1; accepted successful held-out units: 12/18; admitted periods: 48/72.

A is the unchanged current C extension; B is the qualified four-physical-warp late-rounding candidate. The workload is a reset-plus-normalization composite, with four full output pools totaling 72 GiB and 1,152 reset/norm pairs per graph. This is not isolated operator latency or measured DRAM bandwidth.

Audit scope: all. Within each seed, every active slot receives the same deterministic Gaussian BF16 X/R sources and shared random BF16 weight before each normalization. Pool size changes buffer-address reuse in this synthetic repeated-source workload; it is not a production-engine or serving-distribution result.

The direct comparison is the four-physical-warp candidate versus current C; differences from a separate earlier study cannot be attributed solely to warp count.

Pilot samples calibrate one fixed held-out work count and are reported separately. Paired rates use the median of two actual period calls/s per backend, then B/A within each seed and pool. Partial coverage leaves decisions pending. A chosen engineering criterion requires both wall and CUDA-event ratios >=1.05 in all six seeds, exact outputs, complete period NVML observations and frozen headroom. No confidence intervals or independent-sample claim are made.

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4/6 | 1.0003 [0.9998, 1.0056] | 1.0003 [0.9997, 1.0057] | 0/6 |
| 64 | 4/6 | 0.9905 [0.9893, 0.9908] | 0.9905 [0.9892, 0.9908] | 0/6 |
| 1152 | 4/6 | 0.9892 [0.9879, 0.9893] | 0.9892 [0.9877, 0.9893] | 0/6 |

The table uses only closed observed seed pairs; n<6 is partial coverage. Brackets show the observed seed minimum and maximum, not an uncertainty interval. Complete telemetry counts require complete coverage in all four measured periods of that unit.

- Pool 1: pending coverage.
- Pool 64: pending coverage.
- Pool 1152: pending coverage.

NVML samples cover their measured periods only; polling gaps, partial/unavailable observations and failed transports remain in raw evidence. Period event seconds are summed measured intervals, not the prospective duration estimate. Source verification compares local bytes against preserved pins; publication Git objects are not re-fetched or rechecked by this offline program.
