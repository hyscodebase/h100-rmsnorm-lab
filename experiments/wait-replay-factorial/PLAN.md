# Wait-policy × replay-grouping confirmation

Registered in [issue #82](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/82)
before this study collects GPU data. The completed source study contains all
eighteen timings and six qualifications at immutable results commit
`e42a215c1ef13e92616a94ae8d30d68ac6d2784f`.
The declared selection rule chooses the largest candidate passing every prior
criterion, R8 before R1, and omits shapes without a passing candidate. It selects
only 3,328 × 4,096 with R8. Both R1 and R8 passed at that shape; neither passed
at 1,536 rows. The exact prior summary and primary hashes are in `plan.json`,
and local activation recomputes this selection against the reviewed Git blobs.
The prior measurement controller is `9a50b122c4c4103add0bb058f26e3814b30c383f`,
which is distinct from its results-publication commit.

## Selection receipt before activation

1. Finish the replay matrix and run its reporter with `--verify` in a fresh
   subprocess. Do not import that campaign into this one: both use shared
   historical module names. Require 18 successful timings, six successful
   qualifications, 24 closed units, no missing or failed units and a complete
   24-row candidate/seed/backend primary table.
2. Publish those verified replay exports with an immutable Git commit. Set
   `selection.reviewed_source_revision` to that **results-publication commit**,
   separately from GPU controller
   `9a50b122c4c4103add0bb058f26e3814b30c383f`. Set
   `reviewed_summary_sha256` and `reviewed_primary_sha256` to the SHA-256 of the
   exact `results/replay-strategy/summary.json` and `primary.csv` bytes there.
3. Recompute each shape's selection from all three seeds and both backends for
   each candidate, using the original CPU ≤0.50 and wall/event ≥0.99 bars. Select
   R8 before R1 if it passes every comparison, otherwise omit that shape. Final
   `plan.shapes`, its selected map and the complete Williams queue must agree.
   If no shape passes, omit all shapes and do not launch this GPU study.
4. Review the final protocol, set selection state final and register only then.
   Before any local source checks, worker lock or GPU dispatch, queue preflight
   requires exactly four qualifications and 16 timings per selected shape, no
   duplicate, unknown or optional jobs, and each shape/seed's declared Williams
   arm order. The two shapes may be interleaved as frozen in the plan.
   Local campaign startup and report audit compare local summary/primary/pin
   bytes with Git blobs from the reviewed publication commit, check actual
   hashes and the exact known six-file 9a50 controller, require the complete
   prior matrix and recompute the largest passing map. Static remote/unit
   guards require final, nonnull, correctly formatted review provenance and a
   valid shape-to-R1/R8 mapping; the old raw grid is not transported.

The pure selection helper validates the bound exports; it does not substitute
for the prior reporter's raw-record/receipt audit in step 1. Selection tests use
clearly fabricated private fixtures and do not claim completed GPU evidence.

## Question and arms

Does a selected replay grouping plus the requested blocking end event reduce
calling-thread CPU per normalized row by at least 50%, while preserving both
wall and CUDA-event rates within 1% of R32 with a default nonblocking end event?
A is R32/spin, B is R32/blocking, C is selected-R/spin, and D is
selected-R/blocking. All arms use the same observation profile. "Spin" names the
requested PyTorch end-event policy; it is not an independent driver-flag probe.
No scheduler or driver mechanism is inferred from the request alone.

Use fresh qualification seed 6400 for each arm and fresh timing seeds
6401–6404. The selected one-shape protocol has four qualification units and
16 timing units. The Williams rows are A B D C / B C A D / C D B A /
D A C B. Every arm occupies each position once and each ordered adjacent pair
occurs once over the four seeds. The historical balanced backend schedule is
retained and matched across arms within a seed. Inputs are matched across arms
within each timing seed; qualification inputs are separate.

## Measurement and observation

Preserve the frozen 86988d5a23eba930d29f92610b1b46c10fff9508 GPU graph,
32 disjoint normalization/projection pairs per graph, eight streams, graph
inputs, four output comparisons, capture audits, generated kernel binaries and
strict bitwise numerical contract. Only replay grouping R and the requested
`torch.cuda.Event(enable_timing=True, blocking=<arm>, interprocess=False)` end
event differ. The original Replay initializer runs first; only its end event is
replaced. A per-constructor request log binds the actual Python API call.
Qualification temporarily overrides Replay.burst itself to execute selected R
for each of the three graph backends, although the historical checker requests
one replay. The probe calls the saved native function directly, records its
returned event milliseconds and work, and restores the exact method in finally.
All original four output checks and input fingerprints run after the actual R;
the corresponding graph-check payload hash binds each probe to those checks.
Qualification has no measured windows; its configuration contract declares the
60-second timing protocol but does not claim a 60-second qualification run.

Timing uses the **exact frozen native Replay.burst** without per-burst CPU,
rusage, or host-stage wrappers. Callable identity is checked before and after
each window. Burst CPU and stages are explicitly null (not collected, not zero).
The old scientific burst wall/event records and work counts are retained.
Changing R changes burst grouping, queue trajectory and control-event /
synchronize frequency per normalized row. It does not change graph-launch calls
per normalized row, which remain 1/(32 × rows).

Each timing unit has four measured periods of **at least 60 seconds**, each
preceded by the original one-second warmup. The unchanged collector ends on the
first completed burst meeting the target; actual durations and overshoot are
reported. Scoped R and `design.PERIOD=60` apply before workload construction in
both the GPU unit and CPU verifier, and are restored even after exceptions.
For each burst, completed graphs = 8R; normalized rows = 8R × 32 × rows.

A new wrapper calls the exact frozen collect_window. Integer perf_counter_ns,
thread_time_ns and process_time_ns snapshots immediately surround that call.
The primary `cpu_envelope` includes the full historical collector call and its
native replay work, excluding cgroup file reads and outer window metadata. The
secondary `wrapper_cpu_envelope` contains those reads, the post-call identity check and
metadata construction. The entry identity check precedes both envelopes. Snapshot ordering is wall/thread/process before the
call and process/thread/wall after it. Envelope construction lies after its end
snapshots. Window records and scientific blocks/warmups hold identical envelope
payloads; the validator checks exact duplication, deltas, containment and scope.
Both CPU clocks are nonnegative. Process CPU may exceed wall time. Warmup
envelopes are saved but excluded from the primary outcome. No sum of per-burst
CPU is available in this profile. Cgroup snapshots are secondary boundary
observations, not calling-thread CPU measurements.

## Decisions and secondary results

The chosen operational primary bar is D/A ≤0.50 for **inner-window calling-thread
CPU ns per normalized row**, and D/A ≥0.99 for each of wall and CUDA-event
throughput, in every fresh seed, for both backends, for each selected shape.
This is a prospective acceptance bar, not a promised outcome. Per seed/backend,
Y is the ratio of summed inner calling-thread CPU nanoseconds to summed measured
normalized rows across its two measured windows. Wall and CUDA-event throughput each use the median of its two measured
window rates, retaining the earlier study definition. Warmups are excluded.
All seed/backend/arm outcomes, failures and missing pairs remain visible.

Secondary results include process CPU per row, wrapper-inclusive CPU per row,
wall/event rates, window overshoot and original work counts, source/constructor
proof, cgroup boundaries and NVML telemetry. Prespecified interaction is
I = (Y_D − Y_C) − (Y_B − Y_A), in thread CPU ns per normalized row, separately
for every seed/backend. This quantifies the measured interaction and does not
establish scheduler causation. Results from the earlier per-burst instrumented
study are context only: this lighter profile gets fresh matched controls.

## Execution and recovery

There is no global end deadline. Each unit is finite, protected by the existing
remote GPU lock, atomically cached with a durable receipt, and validated before
local acceptance. Source transport contains the 59 unchanged historical files
and exactly six new controller files; no b233 instrumentation is executed or
transported by this study. No arbitrary or legacy controller is accepted.
The local, remote and direct GPU-unit entrypoints refuse unregistered or
provisional protocols. The hard child timeout is 1,000 seconds, with bounded
process-group TERM/KILL cleanup; SSH transport timeout is 1,060 seconds. A pause
marker stops dispatch after the current saved unit. Expected checkpoint time is
about 5–7 minutes, while the hard child limit is about 17 minutes. Cache recovery
precedes collection-window checks and avoids unnecessary GPU reruns.
