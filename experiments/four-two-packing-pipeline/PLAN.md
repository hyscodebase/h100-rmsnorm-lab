# Same-run comparison of qualified four- and two-physical packing

**Prospective registration for Issue #106. No measured result or native runtime capability is claimed.** A separate literal controller/source pin, final source review and native capability checks must be published before calibration. The current two-versus-C campaign remains in its original checkout with unchanged scientific sources.

A is the previously qualified four-physical-warp implementation (56 registers,0 spills); B is the previously qualified two-physical-warp implementation (96 registers,0 spills). Reuse each original source file and require the original PTX/cubin identities. Both have positive fresh/current-C bit-exact qualifications. Preserve both positive summaries, their published revisions, literal12-file controllers, manifest/source identities and matched audits. C remains the unchanged86163ea ELF and supplies fresh untimed reference outputs; it is not a timed backend in this study.

## Question and value

Separate C-comparison campaigns cannot isolate a packing effect across time/seed changes. This paired campaign measures both candidates in every unit using the same immutable seed inputs, memory layout, reset work, collector and period order. It compares whole packing variants, because physical warp count, per-thread mapping and register allocation change together. It does not identify register pressure as a causal mechanism without counters.

## Work and lifecycle

Rows2048, width4096, BF16,epsilon1e-6. Allocate four disjoint18GiB output tensors for72GiB total and immutable source X/R/weight plus a fresh C reference. Active pools1,64,1152. Use the identical8-warp integer reset,1152 serial reset-plus-norm pairs,2304 kernel nodes and2303 edges on one stream. Full active outputs for both backends must match both C outputs before/after each timed period; source hashes and pointers must remain unchanged. Reserve/headroom limits and64MiB comparison temporary bound stay unchanged. No automatic memory shrink.

Reuse the explicitly scoped Python R8 collector with blocking CUDA end-event waits; wall/thread/process CPU cover the replay loop and inter-burst work, not validation/capture. Report event and wall norm-call throughput separately. Pilot7700 uses five actual one-R8 samples of every backend/pool; B=ceil(30/minimum median event duration), with maximum projected wall<=90s. Publish a closed pilot and timing pin before seeds7701..7706.18 units/72 periods use the predeclared six pool permutations and alternatingABBA/BAAB orders in plan.json. Bound each unit900s plus30s cleanup.

## Two-module loading risk

The original candidate loaders both use grouped_kernel/candidate_kernel and refuse already-loaded names. A new loader must keep the original four-packing function/module objects, remove only the known exact pinned module entries, then load the original two-packing files. No unknown module is overwritten. Actual PTX/cubin identity checks for both candidates after warmup and after capture are mandatory. If Triton identity differs or either full output differs, stop before timing and publish that failure; do not waive the check or relabel a new binary as the historical candidate.

## Transport resilience

Keep finite one-unit SSH submission and a shared lock. A disconnected local process launches no next unit. A future explicit read-only recovery path must preserve original failed transport bytes and prove actual supervisor closure, request identity, source/input hashes and original archive members before a human-readable reconciliation. Never rerun a unit with uncertain remote progress. The new coordinator must audit these reconciliations rather than silently treating a failed first SSH as successful.

## Decision and exclusions

Primary paired ratio is B/A from the median of the two norm-call rates per backend, for wall and CUDA-event durations. Two packing is preferred only if both ratios>=1.05 for every one of six seeds at that pool, with exact outputs, headroom and complete telemetry. Four packing is preferred only if both reciprocal ratios>=1.05 for all six. Otherwise neither variant meets the chosen consistent5percent criterion. This is descriptive single-H100 evidence, with no confidence interval or independent-sample assertion. No engine default is changed by this comparison. Retain all timing, gaps and invalid points. Power point samples do not establish energy savings.
