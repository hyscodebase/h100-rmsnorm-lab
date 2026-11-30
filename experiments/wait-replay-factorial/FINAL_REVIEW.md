# Automated model final review: all 16 timing units

This independent raw-data audit covers the registered one-shape factorial at 3,328 × 4,096. It is an automated-model review, not human review, runtime retest, or visual QA.

## Immutable snapshot and completeness

- Data/report commit: `f8b9d586509e809d1b8edb82cfdf5ed903b8c481`.
- `results/wait-replay-factorial/SHA256SUMS` digest: `35a1494a7c1efa9120492c4172116c27ee846f83900c3d0330bfdb30bd3d5228`.
- `python3 experiments/wait-replay-factorial/report.py --closed --verify` passed: complete; 4/4 qualifications, 16/16 timing units, 4/4 seed sets; no missing or failed units.
- The controller pin is six files at revision `67a4f8a0fa05a1b6f03451c67e30b89bc9267831`, manifest SHA-256 `288e55a2225efe2d2ee4bddea8e4af0da419b461fdd22c323c3e15b709c470bd`. The historical workload remains `86988d5a23eba930d29f92610b1b46c10fff9508`. The audit verified the frozen replay-selection evidence and its original publication hashes.

## Independent audit and calculation

All 16 raw timing records had successful receipts and numerical gates. Four arm-specific qualifications used separate seed 6400; the 12 qualification probes bind the selected replay count to their numerical checks. Timing inputs were seed-matched across arms. Williams orders were A-B-D-C, B-C-A-D, C-D-B-A, and D-A-C-B for seeds 6401–6404; all 20 unit intervals, including qualifications, were non-overlapping.

The records contain 64 measured periods and 128 diagnostic windows. They use the registered `window_only` profile; burst CPU and burst stages are null because they were not collected. A/C requested timed nonblocking end events; B/D requested timed blocking events, all non-interprocess. The requests document constructor arguments, not a CUDA flag readback or scheduler mechanism. Work was recomputed from actual bursts: R32 had 20 bursts per period and R8 had 77–79; completed graphs equal bursts × 8 streams × R, and normalized rows equal completed graphs × 32 pairs × 3,328. CUDA-event block totals equal summed burst event times. Integer clock deltas and diagnostic/scientific window-envelope duplication also passed; the report audit checked scope, containment, native-call identity, source identities, qualification matching, and export arithmetic. These calculations use the native 60-second-window profile only; no 20-second per-burst/stage observations were pooled.

For each arm/backend/seed, `Y = sum(inner thread_cpu_ns) / sum(actual normalized rows)` over its two measured periods. Wall and event rates are medians of the two measured period rates. Ratios compare D/A. Interaction is `(Y_D − Y_C) − (Y_B − Y_A)` in thread CPU ns per row.

| Seed | Backend | A CPU ns/row | B | C | D | D/A CPU | D/A wall | D/A event | Interaction ns/row | Bars |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 6401 | Split | 114.240063 | 85.972783 | 114.456807 | 2.005964 | 0.017559 | 0.994562 | 0.995300 | −84.183563 | Pass |
| 6401 | Fused | 112.127347 | 84.423967 | 112.720423 | 2.043806 | 0.018228 | 0.995969 | 0.996717 | −82.973237 | Pass |
| 6402 | Split | 114.601379 | 86.055165 | 114.217743 | 1.797853 | 0.015688 | 0.999614 | 1.000341 | −83.873676 | Pass |
| 6402 | Fused | 112.657208 | 84.686469 | 112.298326 | 1.760405 | 0.015626 | 0.997741 | 0.998467 | −82.567182 | Pass |
| 6403 | Split | 114.707889 | 86.182628 | 113.976137 | 2.474701 | 0.021574 | 0.997257 | 0.997953 | −82.976176 | Pass |
| 6403 | Fused | 112.422640 | 84.527455 | 112.216978 | 2.510701 | 0.022333 | 0.997355 | 0.998080 | −81.811091 | Pass |
| 6404 | Split | 113.928579 | 86.155433 | 114.566766 | 1.912110 | 0.016783 | 0.994798 | 0.995432 | −84.881510 | Pass |
| 6404 | Fused | 112.143317 | 84.360378 | 112.444386 | 1.972550 | 0.017590 | 0.998602 | 0.999236 | −82.688897 | Pass |

Independent raw reductions reproduce `arm-rates.csv`, `primary.csv`, and `factorial.csv`: maximum absolute differences were `1.33e-23`, `3.47e-18`, and `2.85e-14`, respectively. All eight seed/backend comparisons meet the prospective bars: CPU ratio ≤0.50 and wall and CUDA-event rate ratios ≥0.99.

| Backend | Median D/A CPU | Median D/A wall | Median D/A event | Passing seed/backend pairs |
|---|---:|---:|---:|---:|
| Split | 0.017171 | 0.996027 | 0.996693 | 4/4 |
| Fused | 0.017909 | 0.997548 | 0.998273 | 4/4 |

## Scope of conclusion

The registered operational screen passes for this synthetic workload, shape, H100, and software stack. The descriptive interaction is negative in all eight seed/backend cells; it does not identify a scheduler, driver, or queueing cause. These data do not establish performance on other shapes, devices, stacks, or production workloads, and make no confidence-interval or independent-device claim. The final report’s figures require their separately planned generation and visual review; none is claimed here.

The closed report records 64 measured periods, 65.170574 CUDA minutes, and 3,759 in-period NVML samples: median GPU busy 100%, median power 698.326 W, peak VRAM 73,191.25 MiB. These are workload telemetry, not causal evidence.
