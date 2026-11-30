# H100 timing diagnostic continuation

The continuation is collecting. 2/3 new timing units have closed receipts. Three published mode-specific qualification objects are reused with source and payload hashes. 0 cases have both modes within this continuation.

The original mode retains the prior Replay.burst body and collection window. The instrumented mode records its host stages, thread/process CPU time and resource-counter changes, with cgroup snapshots outside its windows. These cgroup boundaries are instrumented-mode observations. Both modes retain the same inputs, residual kernel binaries, backend order and four 24-second measured periods. Every accepted measured unit passed the four-output and immutable-input checks. The reused mode-specific qualifications and frozen measurement-wrapper identities are retained.

| Registered rows | Output width | Completed timing units | Complete mode pairs |
|---:|---:|---:|---:|
| 1,536 | 12,288 | 1 | 0 |
| 3,328 | 4,096 | 1 | 0 |

| Rows | Output width | Seed | Original wall gain | Instrumented wall gain | Change, pp | Original event gain | Instrumented event gain |
|---:|---:|---:|---:|---:|---:|---:|---:|

[Every mode rate](cases.csv) · [Matched mode perturbation](pairs.csv) · [Both backend orders](orders.csv) · [Measured periods](periods.csv) · [Host-call traces](traces.csv) · [Window and cgroup boundaries](windows.csv)

The backend-order table gives both absolute rates and gains for every completed mode/order. A missing partner is left blank until its complete measurement is available. Per-order gain changes use matched rounds and the same first/second backend sequence.

The event-rate diagnostic uses each backend's median of two period values, normalized rows divided by coordinated CUDA-event seconds. Mode comparisons are paired, descriptive measurements at the registered seeds. The added counters can perturb host execution.

## Recorded host stages

0 instrumented calls belong to measured periods. Warm-up traces remain in the export with their own kind.

| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |
|---|---:|---:|---:|
| prefix_seconds | +0.000 | — | — |
| begin_record_seconds | +0.000 | — | — |
| enqueue_seconds | +0.000 | — | — |
| end_record_seconds | +0.000 | — | — |
| synchronize_seconds | +0.000 | — | — |
| elapsed_query_seconds | +0.000 | — | — |
| suffix_seconds | +0.000 | — | — |
| call_wall_seconds | +0.000 | — | — |
| thread_cpu_seconds | +0.000 | — | — |
| process_cpu_seconds | +0.000 | — | — |
| unclassified_wall_minus_thread_cpu_seconds | +0.000 | — | — |

Host stage wall spans overlap CUDA execution. A synchronization wall span can include GPU work and other delays. Wall time minus calling-thread CPU time is unclassified blocking or off-CPU time. These observations alone do not identify a scheduler, driver or device cause. Thread CPU, process CPU, context-switch/fault counters and cgroup snapshots retain their recorded scopes.

The closed checkpoint intervals cover 7.10 minutes. 8 measured periods contain 3.27 CUDA-event minutes and 3.36 wall minutes.

190 in-period NVML samples have median GPU activity 100.0%, median power 698.3875 W and peak residency 71.48 GiB. Per-period sample counts and boundary-inclusive gaps are retained. Aggregate samples describe the observations.

Across this continuation, 217/226 scheduled NVML slots were sampled and 9 were missed. Original slot errors and missing fields remain in the raw JSON.

1 registered units remain uncompleted. Failed units and missing keys are listed in the summary. Complete measured cases alone enter mode comparisons.

[Protocol](../../experiments/timing-continuation/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units](units.csv) · [Device observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild with python3 experiments/timing-continuation/report.py and add --closed at collection closure. Use --verify to reconstruct the exports and compare their bytes. The verifier checks frozen source identities, original checkpoint bytes, scientific gates, traces, closing receipts, queue order and nonoverlapping checkpoint intervals.

## Coverage across the two collections

The earlier study retains its original five-of-eight result. The continuation adds its registered units as they finish. Rows below keep their collection origins. The wide pair spans two sessions and includes its elapsed start-time gap. Temporal variation remains part of every mode contrast.

| Rows | Output width | Seed | Both modes | Original origin | Instrumented origin | Cross-session | Start gap, seconds |
|---:|---:|---:|:---:|---|---|:---:|---:|
| 1,536 | 4,096 | 6101 | True | closed-22-window | closed-22-window | False | +184.817 |
| 1,536 | 4,096 | 6102 | True | closed-22-window | closed-22-window | False | +181.490 |
| 1,536 | 12,288 | 6101 | True | continuation | closed-22-window | True | +7156.498 |
| 3,328 | 4,096 | 6101 | False | continuation | pending | pending | — |

[All timing cases with origin and source hashes](cumulative-cases.csv) · [Cross-session mode comparisons](cumulative-pairs.csv) · [All backend orders](cumulative-orders.csv) · [All host traces](cumulative-traces.csv)
