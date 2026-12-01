# Same-run four- versus two-physical packing reset-plus-normalization pipeline

State: **complete**. Closed pilot: 1/1; accepted successful held-out units: 18/18; admitted periods: 72/72.

A is the qualified four-physical packing; B is the qualified two-physical packing. Current C provides fresh untimed references only. The workload is a reset-plus-normalization composite, with four full output pools totaling 72 GiB and 1,152 reset/norm pairs per graph. This is not isolated operator latency or measured DRAM bandwidth.

Audit scope: all. Within each seed, every active slot receives the same deterministic Gaussian BF16 X/R sources and shared random BF16 weight before each normalization. Pool size changes buffer-address reuse in this synthetic repeated-source workload; it is not a production-engine or serving-distribution result.

This compares whole packing variants within each unit; per-thread mapping, warp count and registers change together, so no pure warp-count or register-pressure causal effect is identified.

Pilot samples calibrate one fixed held-out work count and are reported separately. Paired rates use the median of two actual period calls/s per backend, then B/A within each seed and pool. Partial coverage leaves decisions pending. A chosen engineering criterion requires both wall and CUDA-event ratios >=1.05 in all six seeds for two packing, or both reciprocal ratios >=1.05 for four packing, exact outputs, complete period NVML observations and frozen headroom. No confidence intervals or independent-sample claim are made.

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6/6 | 0.9679 [0.9594, 0.9762] | 0.9679 [0.9594, 0.9762] | 0/6 |
| 64 | 6/6 | 0.9650 [0.9534, 0.9687] | 0.9650 [0.9534, 0.9687] | 0/6 |
| 1152 | 6/6 | 0.9634 [0.9550, 0.9681] | 0.9633 [0.9549, 0.9680] | 0/6 |

The table uses only closed observed seed pairs; n<6 is partial coverage. Brackets show the observed seed minimum and maximum, not an uncertainty interval. Complete telemetry counts require complete coverage in all four measured periods of that unit.

- Pool 1: criterion not met.
- Pool 64: criterion not met.
- Pool 1152: criterion not met.

NVML samples cover their measured periods only; polling gaps, partial/unavailable observations and failed transports remain in raw evidence. Period event seconds are summed measured intervals, not the prospective duration estimate. Source verification compares local bytes against preserved pins; publication Git objects are not re-fetched or rechecked by this offline program.
