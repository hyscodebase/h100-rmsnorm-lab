# H100 timing diagnostic continuation

The continuation is complete. 3/3 new timing units have closed receipts. Three published mode-specific qualification objects are reused with source and payload hashes. The number of complete mode comparisons within this continuation is 1.

The original mode retains the prior Replay.burst body and collection window. The instrumented mode records its host stages, thread/process CPU time and resource-counter changes, with cgroup snapshots outside its windows. These cgroup boundaries are instrumented-mode observations. Both modes retain the same inputs, residual kernel binaries, backend order and four 24-second measured periods. Every accepted measured unit passed the four-output and immutable-input checks. The reused mode-specific qualifications and frozen measurement-wrapper identities are retained.

| Registered rows | Output width | Completed timing units | Complete mode pairs |
|---:|---:|---:|---:|
| 1,536 | 12,288 | 1 | 0 |
| 3,328 | 4,096 | 2 | 1 |

| Rows | Output width | Seed | Original wall gain | Instrumented wall gain | Change, pp | Original event gain | Instrumented event gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,328 | 4,096 | 6101 | +1.489% | +1.614% | +0.125 | +1.488% | +1.614% |

[Every mode rate](cases.csv) · [Matched mode perturbation](pairs.csv) · [Both backend orders](orders.csv) · [Measured periods](periods.csv) · [Host-call traces](traces.csv) · [Window and cgroup boundaries](windows.csv)

The backend-order table gives both absolute rates and gains for every completed mode/order. A missing partner is left blank until its complete measurement is available. Per-order gain changes use matched rounds and the same first/second backend sequence.

The event-rate diagnostic uses each backend's median of two period values, normalized rows divided by coordinated CUDA-event seconds. Mode comparisons are paired, descriptive measurements at the registered seeds. The added counters can perturb host execution.

## Recorded host stages

32 instrumented calls belong to measured periods. Warm-up traces remain in the export with their own kind.

| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |
|---|---:|---:|---:|
| prefix_seconds | +0.000 | +0.000 | +0.000 |
| begin_record_seconds | +0.000 | +0.000 | +0.000 |
| enqueue_seconds | +74.357 | +2.316 | +2.352 |
| end_record_seconds | +0.000 | +0.000 | +0.000 |
| synchronize_seconds | +24.698 | +0.771 | +0.783 |
| elapsed_query_seconds | +0.000 | +0.000 | +0.000 |
| suffix_seconds | +0.001 | +0.000 | +0.000 |
| call_wall_seconds | +99.057 | +3.087 | +3.135 |
| thread_cpu_seconds | +99.047 | +3.086 | +3.135 |
| process_cpu_seconds | +99.153 | +3.090 | +3.138 |
| unclassified_wall_minus_thread_cpu_seconds | +0.009 | +0.000 | +0.001 |

Host stage wall spans overlap CUDA execution. A synchronization wall span can include GPU work and other delays. Wall time minus calling-thread CPU time is unclassified blocking or off-CPU time. These observations alone do not identify a scheduler, driver or device cause. Thread CPU, process CPU, context-switch/fault counters and cgroup snapshots retain their recorded scopes.

The closed checkpoint intervals cover 11.02 minutes. 12 measured periods contain 4.92 CUDA-event minutes and 5.01 wall minutes.

284 in-period NVML samples have median GPU activity 100.0%, median power 698.4490000000001 W and peak residency 71.48 GiB. Per-period sample counts and boundary-inclusive gaps are retained. Aggregate samples describe the observations.

Across this continuation, 325/338 scheduled NVML slots were sampled and 13 were missed. Original slot errors and missing fields remain in the raw JSON.

0 registered units remain uncompleted. Failed units and missing keys are listed in the summary. Complete measured cases alone enter mode comparisons.

[Protocol](../../experiments/timing-continuation/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units](units.csv) · [Device observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild with python3 experiments/timing-continuation/report.py and add --closed at collection closure. Use --verify to reconstruct the exports and compare their bytes. The verifier checks frozen source identities, original checkpoint bytes, scientific gates, traces, closing receipts, queue order and nonoverlapping checkpoint intervals.

## Coverage across the two collections

The earlier study retains its original five-of-eight result. The continuation adds its registered units as they finish. Rows below keep their collection origins. The wide pair spans two sessions and includes its elapsed start-time gap. Temporal variation remains part of every mode contrast.

| Rows | Output width | Seed | Both modes | Original origin | Instrumented origin | Cross-session | Start gap, seconds |
|---:|---:|---:|:---:|---|---|:---:|---:|
| 1,536 | 4,096 | 6101 | True | closed-22-window | closed-22-window | False | +184.817 |
| 1,536 | 4,096 | 6102 | True | closed-22-window | closed-22-window | False | +181.490 |
| 1,536 | 12,288 | 6101 | True | continuation | closed-22-window | True | +7156.498 |
| 3,328 | 4,096 | 6101 | True | continuation | continuation | False | +251.824 |

[All timing cases with origin and source hashes](cumulative-cases.csv) · [Cross-session mode comparisons](cumulative-pairs.csv) · [All backend orders](cumulative-orders.csv) · [All host traces](cumulative-traces.csv)
