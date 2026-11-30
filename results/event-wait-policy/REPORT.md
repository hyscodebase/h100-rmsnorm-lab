# CUDA end-event wait policy on one H100

The campaign is collecting. 2/20 timing units and 4/4 fresh qualifications have closed receipts. 1/10 shape/seed cases have both policies.

The spin arm requests an end event with timing enabled and blocking disabled. The blocking arm requests blocking enabled. Constructor requests are retained for every Replay instance. Both arms use the same host-stage instrumentation, streams, graph work, immutable inputs, captured residual binaries and four 24-second measured periods. Every accepted unit passed the recorded four-output and immutable-input checks.

Each unit retains the controller revision that produced its measurement and its closing origin. The summary records every observed controller lineage and verifies the four measurement files against the current controller. Local validation recoveries bind the accepted canonical record to its preserved rejected source, original receipt and corrected validator source.

Policy contrasts include temporal variation. The per-seed table records both remote checkpoint start timestamps, their absolute gap in seconds and each measurement's controller revision. Checkpoint starts precede that process's setup and numerical checks.

## Registered operational screen

For each backend and shape, every one of five matched seeds must use at most 50% of the spin arm's measured-burst main-thread CPU seconds per normalized row while retaining at least 99% of its median CUDA-event throughput. These are chosen operational criteria for this synthetic workload and recorded stack. A shape decision remains pending until all five pairs cover both backends.

CPU per row is total measured-burst thread CPU time divided by total normalized rows in that backend's two measured periods. CUDA-event throughput is the median of the two period rates. Warm-up traces are exported with their own markers. Process CPU time is retained separately.

| Rows | Output width | Backend | Complete seeds | CPU ratio median | Event-rate ratio median | Joint passes | Outcome |
|---:|---:|---|---:|---:|---:|---:|---|
| 1,536 | 4,096 | split | 1/5 | 0.005 | 1.005 | 1/1 | pending |
| 1,536 | 4,096 | fused | 1/5 | 0.006 | 1.003 | 1/1 | pending |
| 3,328 | 4,096 | split | 0/5 | — | — | 0/0 | pending |
| 3,328 | 4,096 | fused | 0/5 | — | — | 0/0 | pending |

Collection paused after the first spin timing while the local qualification-decoding validator was corrected. Its completed GPU record was recovered from the preserved rejected evidence. The first pair's checkpoint-start gap includes that repair pause, and the pair contributes to the registered outcomes.

[Every seed/backend ratio and criterion](primary.csv) · [Absolute backend rates and CPU accounting](backend-rates.csv) · [Policy fusion rates](cases.csv) · [Both backend orders](orders.csv)

Missing policies remain blank in the per-seed table. Every completed pair remains in the calculation regardless of its result. The seed pairs and counterbalanced policy order give a bounded comparison with temporal variation. The constructor requests and pinned PyTorch binding document the intervention, and the measurements describe its observed behavior.

## Host stages and resources

139 instrumented calls belong to measured periods.

| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |
|---|---:|---:|---:|
| prefix_seconds | 0.001 | 0.000 | 0.000 |
| begin_record_seconds | 0.003 | 0.000 | 0.000 |
| enqueue_seconds | 0.738 | 0.006 | 0.009 |
| end_record_seconds | 0.001 | 0.000 | 0.000 |
| synchronize_seconds | 198.077 | 1.394 | 3.165 |
| elapsed_query_seconds | 0.004 | 0.000 | 0.000 |
| suffix_seconds | 0.005 | 0.000 | 0.000 |
| call_wall_seconds | 198.829 | 1.401 | 3.168 |
| thread_cpu_seconds | 92.193 | 0.009 | 1.420 |
| process_cpu_seconds | 92.447 | 0.011 | 1.422 |
| unclassified_wall_minus_thread_cpu_seconds | 106.636 | 1.374 | 2.165 |

Host-stage wall intervals overlap GPU execution. Synchronization duration can include GPU work and other delays. Wall minus thread CPU time is unclassified blocking or off-CPU time. These counters retain their recorded scopes and do not identify the underlying scheduler, driver or device cause.

[Requested end-event flags](event-requests.csv) · [Per-call traces](traces.csv) · [Windows and cgroup observations](windows.csv) · [Periods and sample coverage](periods.csv)

The checkpoint intervals cover 11.14 minutes. 8 measured periods contain 3.24 CUDA-event minutes and 3.31 wall minutes.

194 in-period NVML observations have median GPU activity 100.0%, median power 698.169 W and peak residency 33.85 GiB. Sample counts, boundary-inclusive query gaps and per-field observation counts remain available.

469/485 scheduled NVML slots were sampled and 16 were missed. Original query errors and absent metric values remain in the raw JSON.

18 registered units are uncompleted or unsuccessful. Their keys and failed units are listed in the summary.

[Registered protocol](../../experiments/event-wait-policy/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [NVML observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild with python3 experiments/event-wait-policy/report.py. Add --closed when collection closes and use --verify to reconstruct the exports byte for byte. The audit validates source and constructor identities, scientific gates, same-input pairing, fresh-seed independence, trace containment, receipts, queue order and nonoverlapping checkpoint intervals.
