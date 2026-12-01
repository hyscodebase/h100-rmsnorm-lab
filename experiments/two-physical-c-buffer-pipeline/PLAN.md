# Conditional two-physical-warp reset-plus-normalization pipeline

This prospective performance protocol belongs to Issue #104; executable registration status is recorded in plan.json. The two-physical-warp qualification completed all 16 units positively and was published and reviewed at `89824341d0018cdfbb35955df9412cb77ad26eca`. Registration binds those actual prerequisite bytes; it is not a performance result or a runtime capability. GPU allocation and Torch/Triton imports still require this pipeline's separate literal nine-file source pin, reviewed host configuration, CPU source/build checks and supervised shared lock. No pilot or held-out result for this pipeline is claimed here.

## Fixed comparison and prerequisite

A is the unchanged current vLLM v0.34.0 `_C::fused_add_rms_norm` extension, upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, ELF SHA256 `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`. B is the source-pinned candidate `experiments/current-two-physical-qualification/candidate_kernel.py` at `9a1b829706336a721af4bb8de9e1f9a63b2be588`, SHA256 `521163cf77cda584b5fbc5b0641eb922128cfe07a0b72700c8a58f149c85199f`. The candidate is loaded from that original qualification namespace; it is not copied here.

Before any performance admission, authenticate the published complete positive two-warp qualification: 16 closed qualified units, both outputs exactly equal,256 baseline and256 candidate calls, the published summary and standalone matched-reference audit, the reviewed report source bytes, source pin `f208c79a4979ca5327a46b10863b356bc687f62b4d6c4acc85155f80bfb0700b`, source controller revision `7061e4b508c1daec68ce2c181816c43b7cb55a7e` and all12 controller files. Build manifest `762d59a53aa0be2cc3ca96aecdee7532302c49448735d69c4ebbf22d4ffe5c3e` and source identity `dfd810c9c6f11e82dfc29264b58fa5bc0cd64f082ac1ea03632e330e8b8957f9` must match. The qualification contract authenticates the original C build and permits only its candidate-inclusive source-identity field to differ; the C ELF stays unchanged.

The published summary SHA256 is `3e922d1facec50b67025f0e9bb5aeaa6a55f6d22edc272379396f5472b74bd75`, matched audit SHA256 is `df3e303da33be4667a70dad7b5781d9f0b7cd47b3ae2179227e5da1a2a9ae6ba`, and reviewed reporter SHA256 is `9204a95a6d8fa7b612a10242045450e1c1c38e37e9d1aaab0b7ebde2eb0aa4f1`. The actual unique candidate identity is two warps, 96 registers, zero spills, PTX SHA256 `cdde3042df4206064f0d2401926cc35476941f9afced8eba9bbdadde891bda26` and cubin SHA256 `e2e2085c38de51ed9806b947d8701233e312efc03ac7f8d35c3bd315090b1901`. Every qualification unit must retain this identity, and the performance runtime must match it before timing. Missing or altered metadata must fail before imports. Legacy transport argument names `ablation_summary`, `matched_audit` and proof label `ablation_pin_sha256` are compatibility labels referring only to this new two-warp qualification. They do not authorize an older eight-warp result.

## Unchanged workload and memory

Use rows2048, width4096, BF16 and epsilon1e-6. Allocate four full output tensors (X/R for each implementation), each18 GiB, for72 GiB constant persistent output storage. Active pool sizes are1,64 and1152 slots. Both implementations retain disjoint storage; only one is active in each timed period. Keep immutable shared source X/R (32 MiB), one shared BF16 weight (8 KiB), and a fresh current-C reference (32 MiB). Every active slot receives the same source values for that seed.

Each graph has1152 serial reset-plus-normalization pairs,2304 kernel nodes, one CUDA stream. Pair i uses slot i modulo P. The unchanged integer bit-copy reset executes with8 warps; the candidate executes with4 physical warps. Their artifacts are collected by a local bounded metadata reader so the qualification helper's2-warp candidate check is never applied to reset8. Reset operates on one8,388,608-element slot at a time; no whole-pool32-bit index is used. Reset before every normalization removes accumulating recurrence.

Require at least72 GiB +4 GiB reserve +64 MiB source/reference +8 KiB weight free before allocation, then at least4 GiB free after all captures. No automatic shrink. Inspect actual graph nodes/edges/types via an already-loaded non-stub libcudart handle; require2304 kernel nodes and a single2303-edge chain with identical backend topology. Preserve actual API status and artifacts. OOM, unexpected binary/resources, topology or runtime errors stop the unit and preserve the checkpoint.

Before and after every measured block, compare both outputs of every active slot in both implementations against a fresh current-C reference. Require zero bit mismatches, immutable source/weight hashes and unchanged disjoint pointers. Comparison temporaries stay within64 MiB even on mismatch; never clone/hash the full72 GiB pool. Failed timing observations remain ineligible evidence and are not used for performance admission.

## Pilot and held-out schedule

Pilot seed7600: five samples of exactly one R8 burst for each A/B × P1/64/1152 condition. Compute each condition's median actual CUDA-event and wall duration. Set B = ceil(30 / minimum median R8 CUDA-event seconds), and require B × maximum median R8 wall seconds <=90. Publish the positively closed pilot and freeze all six condition medians/projections in an external immutable TIMING_PIN before held-out execution. Pilot samples are calibration evidence, not held-out results.

| Seed | Pool order | Backend order |
| ---: | --- | --- |
|7601|1,64,1152|ABBA|
|7602|64,1152,1|BAAB|
|7603|1152,1,64|ABBA|
|7604|1,1152,64|BAAB|
|7605|1152,64,1|ABBA|
|7606|64,1,1152|BAAB|

The18 units contain72 periods. Every period runs the same frozen B bursts ×8 graph replays, with blocking end events, both events and replays on the same current stream. Work is8B×1152 reset calls and normalization calls. Calling-thread CPU covers the whole replay loop including inter-burst bookkeeping. Unit deadline900 seconds plus30-second supervisor cleanup remains unchanged.

Keep the original threaded1-second NVML method unchanged. Preserve raw valid/partial/error/unavailable samples, actual timestamp gaps, query envelopes and incomplete coverage; do not repair or interpolate samples. Missing telemetry does not reject a numerical/timing unit, but complete telemetry remains necessary for an engineering recommendation.

## Interpretation

Report all six paired B/A wall and CUDA-event throughput ratios per pool, using median of the two period rates per backend. A chosen engineering recommendation requires both ratios >=1.05 for every seed, exactness, fixed headroom and complete telemetry. No confidence interval or independent-sample claim is planned. The16 modeled X/R bytes per element exclude weights, cache effects and additional C rereads and are not measured DRAM traffic.

This is a synthetic repeated-source reset-plus-normalization composite, not isolated operator latency or production-engine behavior. The direct comparison is two-warp candidate versus current C. Similar methods in an earlier eight-warp study do not establish a cross-study causal effect of warp count. Pausing takes effect after an atomic unit; a local disconnect never launches the next unit.
