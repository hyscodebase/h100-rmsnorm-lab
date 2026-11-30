# Wait policy × replay grouping with whole-window CPU accounting

The campaign is collecting. 15/16 timing units and 4/4 arm-specific qualifications have closed receipts. 3/4 shape/seed sets cover all four arms.

A uses R32 with a spin end-event request. B uses R32 with a blocking request. C uses the selected replay count with a spin request. D uses the selected count with a blocking request. The audit reconstructs the largest passing R8-before-R1 selection from the completed prior replay study's primary data and summary, checks its reviewed Git publication revision and file hashes, and retains all three selection input files in the inventory. Candidate selection and publication provenance are retained in the registered plan and summary. The four Williams rows balance arm positions and first-order predecessor assignments across the fresh seeds.

Each arm captures the same 32-pair graphs and uses eight streams. A burst launches 8 × R graphs and processes 8 × R × 32 × input rows normalized rows. Actual completed bursts and rows determine each period's denominator. R changes grouping, the queue trajectory and control-event/synchronization frequency together. Graph launches per normalized row remain constant.

## Chosen operational criteria

D/A must use at most 50% of A whole-inner-window calling-thread CPU per normalized row and retain at least 99% of A wall throughput and 99% of A coordinated CUDA-event throughput. Every one of 4 fresh seeds must meet all three criteria for both backends. The shape decision stays pending until every four-arm seed set is complete. These thresholds are chosen operational criteria for the recorded workload and stack.

CPU per row sums the historical collect_window calling-thread CPU counter deltas over the backend's two measured periods and divides by their summed actual normalized rows. This inner interval includes native burst execution and between-burst collector bookkeeping. It excludes cgroup reads and outer diagnostic metadata. CPU counters are sampled at window boundaries and Replay.burst retains its native callable. This whole-window scope differs from the prior replay study's measured-burst CPU scope and the CPU estimates are not pooled across the two studies.

Each of four measured periods has a minimum of 60 seconds and follows a 1-second warmup. Whole bursts can overrun the minimum. Wall and CUDA throughput each use the median of the backend's two actual period rates. Warmups retain separate rows. Every window exports exact inner and wrapper counter boundaries, durations and the outer-minus-inner differences. Process CPU includes other process threads and can exceed elapsed wall time. Outer-minus-inner differences describe the recorded scopes and do not isolate a causal profiler cost.

| Shape | Backend | Complete seed sets | Median D/A CPU/row | Median wall ratio | Median CUDA ratio | Joint passes | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| 3328×4096, selected R8 | split | 3/4 | 0.018 | 0.997 | 0.998 | 3/3 | pending |
| 3328×4096, selected R8 | fused | 3/4 | 0.018 | 0.997 | 0.998 | 3/3 | pending |

[Every seed/backend ratio and criterion](primary.csv) · [Absolute four-arm rates and CPU accounting](arm-rates.csv) · [Both backend orders](orders.csv)

## Secondary factorial contrast and chronology

For each seed/backend, Y is whole-inner-window thread CPU ns per normalized row. The descriptive interaction is I = (Y_D − Y_C) − (Y_B − Y_A). All four Y values and both blocking-minus-spin differences remain in the table. The contrast can have either sign. It describes these recorded arm outcomes and does not identify an internal driver, scheduler or queueing cause.

The paired primary table retains each arm's remote start/finish timestamps and measurement-controller identity, A/D absolute start gap and the four-arm start span. Starts precede setup and numerical validation. Williams order and seed pairing retain temporal variation. Missing arms stay explicit and no registered seed is dropped or replaced.

[Per-seed factorial contrasts](factorial.csv) · [Whole-window counters and cgroup observations](windows.csv) · [Measured periods, work, overrun and NVML coverage](periods.csv)

## Source, qualification and resources

Each arm has a fresh qualification with its actual R. The graph-check probe records the originally requested replay count, executed R, streams, normalized work and post-graph numerical-check hash. End-event records describe Python constructor requests. The scientific outcomes measure the behavior under those requests and do not claim a CUDA flag getter result. All arms require the same native window-only profile, immutable inputs, captured binary identities and numerical gate.

[Replay and CPU-scope contracts](replay-contracts.csv) · [Actual-R qualification probes](qualification-probes.csv) · [Event constructor requests](event-requests.csv)

This is a controlled synthetic workload on one H100 and one software stack. Seeds provide fresh inputs within the same device/session context. No statistical confidence interval or independent-device sample claim is made. Wall and CUDA-event durations have distinct recorded scopes.

60 measured periods cover 61.06 wall minutes and 61.04 coordinated CUDA-event minutes. Remote checkpoint intervals cover 102.09 minutes.

Whole-inner-window thread/process CPU totals are 2531.079/2535.156 seconds. Wrapper thread/process totals are 2531.120/2535.197 seconds.

3523 in-period NVML observations have median GPU activity 100.000%, median power 698.322 W and peak VRAM 73191.250 MiB. Per-field counts and boundary-inclusive query gaps remain in the summary and period table.

4077/4231 scheduled NVML slots were sampled and 154 were missed. Original errors and absent values remain in raw JSON. 1 registered units are uncompleted or unsuccessful.

[Registered protocol](../../experiments/wait-replay-factorial/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and source identities](units.csv) · [Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)

Rebuild with python3 experiments/wait-replay-factorial/report.py, add --closed at collection close, and use --verify to reconstruct every export byte for byte. Native audit requires final registered selection and a formal source pin. It validates current source identity, actual-R work/probes, constructor requests, numerical gates, immutable inputs/captured binaries, backend pairing, window envelope containment, fresh-seed independence, receipts and frozen checkpoint chronology/non-overlap. Raw receipt history and every imported local validator source are included in the SHA inventory.
