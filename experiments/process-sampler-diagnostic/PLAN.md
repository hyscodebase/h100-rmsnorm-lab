# Draft isolated-process telemetry diagnostic

Registration is false. No executable GPU runtime, native capability or GPU proof exists for this draft. The current row-size study remains unchanged and keeps the H100; this follow-up must not start another GPU job or change its checkout while it runs.

## Question and scope

Can a preinitialized, independent Python sampler process meet the existing one-second observation coverage rules while preserving the throughput of a same-process sampler thread? Prior closed studies retain2–4second host query envelopes and missing sample intervals. Those envelopes include Python, OS scheduling and multiple NVML queries; they do not identify an NVML API delay or a GIL/driver cause. A process comparison changes initialization, IPC, scheduling and interpreter ownership together. It is a diagnostic of the complete sampling method, not isolated GIL causality.

## Prospective matched workload

Use the identical qualified four-physical packing normalization kernel in both arms, not four versus two packing. Retain original normalization/reset source and PTX/cubin identities,2048×4096 BF16 inputs,72GiB disjoint output allocation, active pools1/64/1152,1152serial reset+norm pairs/graph and Python R8/blocking-event collector. Both arms receive identical immutable source X/R/weight and fresh untimed current-C full-row references. Every active output is checked before/after every measured period. No GPU source or instrumentation changes are allowed inside a registered cohort.

The thread and process use the same instrumented NVML reader and fields. Record per-function host start/end/status as well as each complete query envelope. These remain host intervals, not dynamic GPU instruction counters or energy. Initialize either sampler outside measured time. A ready process must acknowledge the registered source and successful NVML initialization before a period can begin. Use a bounded private regular-file JSONL stream so a GIL-delayed parent reader cannot block the child's observation writes. Preserve partial/crash bytes and explicit completion status.

Tentative fresh pilot7900:five R8 samples for each of6arm/pool conditions; derive one common count from all medians (fastest event projection>=30s,max wall<=90s). Freeze count, source, reader and binary identities before7901..7906×3pools=18units/72periods. Six pool permutations and marginal ABBA/BAAB balance follow the previous finite queue. Shared GPU lock,900s+30s public-supervisor lifecycle, bounded sampler startup/stop/owned-child termination and Linux parent-death protection remain required. No input or criterion tuning after held-out collection begins.

## Admission and interpretation

Primary descriptive records:each arm's per-period valid/partial/error points, first/last gaps, internal gaps>1.5s, query-end overruns and per-function/envelope/lateness distributions, paired within seed/pool. Preserve all observations. A prospective operational process-sampler eligibility rule requires all36process periods to pass unchanged complete-coverage rules and both wall/event throughput ratios(process/thread)>=.99 for every18seed/pool pair, plus exactness/headroom/source/binary gates. This does not imply improvement if the thread also succeeds, nor a population confidence interval, energy savings, default-engine adoption or hardware cause.

Before activation:complete the running row-size cohort, implement/review source and lifecycle, publish a separate issue/source pin/configuration, pass actual native CPU/source/build/sampler-startup checks and a fresh positive pilot. The current files implement bounded CPU stream framing/validation and a capability-guarded prospective NVML reader with synthetic ctypes tests. A generic owned-child lifecycle is tested with temporary CPU-only helper scripts. The common sampling loop, raw call-start/end log, guarded thread adapter and Linux parent/lock/prctl guard have CPU fixtures; ctypes/NVML/prctl are mocked. The actual sampler-child integration, real Linux parent-death/reader qualification and GPU admission remain unimplemented.
