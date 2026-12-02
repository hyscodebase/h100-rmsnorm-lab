# Registered paired768/2048-row packing comparison

Issue119/PR120. Prospectively registered after completed512/2048 and1024/2048 cohorts. This data-informed follow-up is not global preregistration. Source implementation and CPU tests exist; actual source pin, server/source/build preparation and fresh pilot remain required before held-out GPU measurements. Execution-state metadata is a snapshot at source registration.

## Question and controls

Does the within-unit four/two-physical-variant throughput ratio differ between768 and2048 rows? Use the original A=four-physical and B=two-physical candidate sources and their original PTX/cubin/register/spill identities. Current C++ is an untimed exactness reference. The new768-row condition was not part of the earlier standalone qualification; its actual candidate/reset/full-output checks must pass in the new pilot. Neither packing variant is retuned.

Keep four full[1152,2048,4096]BF16 output tensors totaling72GiB and active pools1/64/1152. Prefix graphs operate on the first768 rows of the same immutable full2048-row source and slot views. Full2048-row graphs initialize both active outputs first. Every period validates both complete2048-row outputs before and after timing, including unchanged tails. Preserve source hashes/pointers, explicit alias/disjoint relationships, chunked<=64MiB comparison temporaries and>=4GiB postcapture headroom. No automatic shrink.

The reset JIT body is unchanged:8warps and block1024; the prefix wrapper supplies3145728 per-slot elements and3072blocks. Validate the new prefix reset bit copy and freeze its actual pilot codegen; the original2048 reset binary remains mandatory. Each graph has1152serial reset/norm pairs,2304nodes and2303edges on one stream. Candidate binaries must match original qualification at both sizes.

## Schedule and analysis

Fresh8300pilot:2sizes×2variants×3pools×5R8 samples. Derive per-size B=ceil(30/minimum of all six condition median event seconds), require B×maximum median wall<=90s, and publish all12condition medians plus both work counts before timing. These are projections, not guaranteed actual duration bounds. Never copy previous79/202 counts.

Fresh8301..8306×3pools gives18units/144periods,8periods per unit. The literal design.json fixes six pool permutations and balanced marginal size/backend orders; it is not a fully orthogonal factorial design. Same work within each size, Python R8 collector and blocking end events. Preserve all raw bursts, periods, timestamps, exactness/source/binary/graph/headroom observations and telemetry gaps.900s unit deadline plus30s cleanup; stop on error, preserve original bytes and never automatically reuse a failed output name. Store a checkpoint after each complete unit and support pause/stop/resume. No overlapping GPU workload.

Primary analysis:all paired wall/event B/A rates per size/pool and within-unit(B/A768)/(B/A2048). Original>=5% preference requires all6seeds on both clocks plus exactness, headroom and complete full-memory telemetry. Performance-component outcomes remain separate from complete adoption. Keep the original full-query per-period sampler; no narrow policy substitution or retrospective telemetry pass.

Both completed selection cohorts are exact-SHA/literal-publication/inventory-bound to main bb28248f3b0bfc9bb4a9ea473f3f7dcab6db5ab1, in source preparation and offline reports. The interrupted midpoint6periods stay outside admitted counts. Different sizes change grid, reset work and active working set together; no isolated warp/register/cache/HBM cause, populationCI, energy saving or serving default claim. Scope is one H100 and the frozen software/synthetic workload.
