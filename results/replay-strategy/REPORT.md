# Replay grouping with blocking CUDA-event waits

The campaign is collecting. 3/18 timing units and 6/6 selected-R qualifications have closed receipts. 0/6 shape/seed sets cover R1, R8 and R32.

All arms request a blocking timed end event and use the same five-stage host instrumentation. R selects graph replays per stream within a burst. The captured graphs contain 32 independent pairs and use eight streams. One burst launches 8 × R graphs and processes 8 × R × 32 × input rows normalized rows. A period with B bursts therefore launches B × 8 × R graphs. The graph-launch count per normalized row is constant across arms.

R changes grouping, the queue-depth trajectory and control-event/synchronization frequency together. Each burst records two control events and eight completion events and makes one host synchronization call. These controlled frequencies are exported per normalized row. Every accepted measured unit passed the four-output, immutable-input and captured residual-binary checks.

Fresh qualification seed 6300 exercises the selected R for the original graph check that requested one replay. The probe records its requested/executed count, streams, normalized work, event duration and the SHA-256 of the subsequent backend graph checks. Each strategy has its own qualification and source/cache identity.

[Replay work contracts](replay-contracts.csv) · [Selected-R qualification probes](qualification-probes.csv) · [Requested blocking event flags](event-requests.csv)

## Registered operational screen

R1 and R8 are each compared with the matched R32 blocking reference. For both backends in every one of three complete seed pairs, the candidate must use at most 50% of reference measured-burst main-thread CPU seconds per normalized row and retain at least 99% of both reference wall throughput and reference median CUDA-event throughput. These are chosen operational criteria for the recorded synthetic workload and stack. Decisions remain pending until all three seed pairs cover both backends.

CPU per row is total measured-burst thread CPU time divided by normalized rows in that backend's two measured periods. The measured CPU interval includes instrumentation work, and the number of instrumented calls per normalized row changes with R. Wall and event throughput each use the median of two period rates. Warm-up traces and process CPU time retain separate fields.

Thread and process CPU values are sampled per instrumented Replay.burst. The CPU-per-row criterion therefore excludes loop/control bookkeeping between bursts and CPU use outside measured burst calls. Since R changes the number of burst calls per normalized row, that excluded overhead may also vary with R. The separate wall-throughput criterion retains elapsed time across the whole measured loop.

| Rows | Width | Candidate | Backend | Complete seeds | CPU ratio median | Wall ratio median | Event ratio median | Joint passes | Outcome |
|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| 1,536 | 4,096 | r1 | split | 0/3 | — | — | — | 0/0 | pending |
| 1,536 | 4,096 | r1 | fused | 0/3 | — | — | — | 0/0 | pending |
| 1,536 | 4,096 | r8 | split | 0/3 | — | — | — | 0/0 | pending |
| 1,536 | 4,096 | r8 | fused | 0/3 | — | — | — | 0/0 | pending |
| 3,328 | 4,096 | r1 | split | 0/3 | — | — | — | 0/0 | pending |
| 3,328 | 4,096 | r1 | fused | 0/3 | — | — | — | 0/0 | pending |
| 3,328 | 4,096 | r8 | split | 1/3 | 0.020 | 0.999 | 0.999 | 1/1 | pending |
| 3,328 | 4,096 | r8 | fused | 1/3 | 0.021 | 0.999 | 0.999 | 1/1 | pending |

[Every candidate/seed/backend ratio and criterion](primary.csv) · [Absolute backend rates and CPU/work accounting](backend-rates.csv) · [Per-strategy fusion rates](cases.csv) · [Both backend orders](orders.csv)

The per-seed table records each strategy's remote checkpoint start, finish, measurement-controller revision and absolute candidate/reference start gap. Checkpoint starts precede setup and numerical verification. The fixed rotating queue and seed pairing retain temporal variation. Missing partners remain blank, and every completed pair contributes to its registered outcomes.

## Recorded host stages and device observations

2341 instrumented calls belong to measured periods. Warm-up calls retain their own markers.

| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |
|---|---:|---:|---:|
| prefix_seconds | 0.033 | 0.000 | 0.000 |
| begin_record_seconds | 0.066 | 0.000 | 0.000 |
| enqueue_seconds | 77.505 | 0.001 | 2.352 |
| end_record_seconds | 0.032 | 0.000 | 0.000 |
| synchronize_seconds | 214.878 | 0.043 | 0.783 |
| elapsed_query_seconds | 0.110 | 0.000 | 0.000 |
| suffix_seconds | 0.141 | 0.000 | 0.000 |
| call_wall_seconds | 292.765 | 0.044 | 3.133 |
| thread_cpu_seconds | 77.988 | 0.001 | 2.352 |
| process_cpu_seconds | 78.721 | 0.001 | 2.355 |
| unclassified_wall_minus_thread_cpu_seconds | 214.777 | 0.043 | 0.783 |

Host-stage intervals overlap GPU execution. Synchronization duration can include device work and other delays. Wall minus thread CPU time is unclassified blocking or off-CPU time. These observations preserve their recorded scopes. The grouping comparison does not isolate queue depth from synchronization frequency or establish an internal driver/scheduler cause.

[Per-call traces](traces.csv) · [Windows and cgroup observations](windows.csv) · [Period work and NVML coverage](periods.csv)

The checkpoint intervals cover 18.79 minutes. 12 measured periods contain 4.85 CUDA-event minutes and 4.88 wall minutes.

277 in-period NVML observations have median GPU activity 100%, median power 698.243 W and peak residency 71.48 GiB. Per-field counts and boundary-inclusive query gaps remain available.

723/758 scheduled NVML slots were sampled and 35 were missed. Original query errors and absent metric values remain in raw JSON.

15 registered units are uncompleted or unsuccessful. Missing keys and failed units are listed in the summary.

[Protocol](../../experiments/replay-strategy/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [NVML observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild with python3 experiments/replay-strategy/report.py, add --closed when collection closes, and use --verify to reconstruct every export byte for byte. The audit checks current source identities, selected-R graph work, probes, constructor flags, numerical gates, matched inputs and backend orders, fresh-seed independence, traces, receipts and checkpoint order/overlap.
