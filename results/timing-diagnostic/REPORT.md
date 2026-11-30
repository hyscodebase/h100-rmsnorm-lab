# H100 host-call and CUDA-event timing diagnostic

The campaign is collecting. 3/8 registered timing units and 6/6 fresh mode-specific qualifications have closed receipts. 1 shape/seed cases have both modes.

The original mode retains the prior Replay.burst body and collection window. The instrumented mode records its host stages, thread/process CPU time and resource-counter changes, with cgroup snapshots outside its windows. These cgroup boundaries are instrumented-mode observations. Both modes retain the same inputs, residual kernel binaries, backend order and four 24-second measured periods. Every accepted measured unit passed the four-output and immutable-input checks. Mode-specific qualifications and wrapper source identities are retained.

| Registered rows | Output width | Completed timing units | Complete mode pairs |
|---:|---:|---:|---:|
| 1,536 | 4,096 | 3 | 1 |
| 1,536 | 12,288 | 0 | 0 |
| 3,328 | 4,096 | 0 | 0 |

| Rows | Output width | Seed | Original wall gain | Instrumented wall gain | Change, pp | Original event gain | Instrumented event gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,536 | 4,096 | 6101 | +10.408% | +9.127% | -1.282 | +1.159% | +1.319% |

[Every mode rate](cases.csv) · [Matched mode perturbation](pairs.csv) · [Both backend orders](orders.csv) · [Measured periods](periods.csv) · [Host-call traces](traces.csv) · [Window and cgroup boundaries](windows.csv)

The backend-order table gives both absolute rates and gains for every completed mode/order. A missing partner is left blank until its complete measurement is available. Per-order gain changes use matched rounds and the same first/second backend sequence.

The event-rate diagnostic uses each backend's median of two period values, normalized rows divided by coordinated CUDA-event seconds. Mode comparisons are paired, descriptive measurements at the registered seeds. The added counters can perturb host execution.

## Recorded host stages

135 instrumented calls belong to measured periods. Warm-up traces remain in the export with their own kind.

| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |
|---|---:|---:|---:|
| prefix_seconds | +0.000 | +0.000 | +0.000 |
| begin_record_seconds | +0.001 | +0.000 | +0.000 |
| enqueue_seconds | +0.424 | +0.003 | +0.006 |
| end_record_seconds | +0.000 | +0.000 | +0.000 |
| synchronize_seconds | +199.001 | +1.400 | +3.334 |
| elapsed_query_seconds | +0.002 | +0.000 | +0.000 |
| suffix_seconds | +0.002 | +0.000 | +0.000 |
| call_wall_seconds | +199.431 | +1.403 | +3.337 |
| thread_cpu_seconds | +181.067 | +1.387 | +1.425 |
| process_cpu_seconds | +181.299 | +1.389 | +1.426 |
| unclassified_wall_minus_thread_cpu_seconds | +18.364 | +0.000 | +2.333 |

Host stage wall spans overlap CUDA execution. A synchronization wall span can include GPU work and other delays. Wall time minus calling-thread CPU time is unclassified blocking or off-CPU time. These observations alone do not identify a scheduler, driver or device cause. Thread CPU, process CPU, context-switch/fault counters and cgroup snapshots retain their recorded scopes.

The closed checkpoint intervals cover 15.51 minutes. 12 measured periods contain 4.73 CUDA-event minutes and 5.03 wall minutes.

288 in-period NVML samples have median GPU activity 100.0%, median power 698.461 W and peak residency 33.85 GiB. Per-period sample counts and boundary-inclusive gaps are retained. Aggregate samples describe the observations.

Across qualifications and timing, 671/694 scheduled NVML slots were sampled and 23 were missed. Original slot errors and missing fields remain in the raw JSON.

5 registered units remain uncompleted. Failed units and missing keys are listed in the summary. Complete measured cases alone enter mode comparisons.

[Protocol](../../experiments/timing-diagnostic/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units](units.csv) · [Device observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild with python3 experiments/timing-diagnostic/report.py and add --closed at collection closure. Use --verify to reconstruct the exports and compare their bytes. The verifier checks frozen source identities, original checkpoint bytes, scientific gates, traces, closing receipts, queue order and nonoverlapping checkpoint intervals.
