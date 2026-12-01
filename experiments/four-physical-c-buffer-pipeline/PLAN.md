# Conditional four-physical-warp reset-plus-normalization pipeline

This is the registered performance protocol for Issue #92. The four-physical-warp qualification completed all 16 units positively and was published and reviewed at `e06a81d0d58ea851757879a8e0a1a326dd202fa3`. Registration binds those actual prerequisite bytes; it is not a performance result or a runtime capability. GPU allocation and Torch/Triton imports still require this pipeline's separate literal nine-file source pin, reviewed host configuration, CPU source/build checks and supervised shared lock. No pilot or held-out result for this pipeline is claimed here.

## Fixed comparison and prerequisite

A is the unchanged current vLLM v0.34.0 `_C::fused_add_rms_norm` extension, upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, ELF SHA256 `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`. B is the source-pinned candidate `experiments/current-four-physical-qualification/candidate_kernel.py` at `9766027186dec9e42a2f64c794ea8855e804e74e`, SHA256 `8584ce788b35a6478810bf14ada97aee6ca5f0357359b99df5782c82609080ab`. The candidate is loaded from that original qualification namespace; it is not copied here.

Before any performance admission, authenticate the published complete positive four-warp qualification: 16 closed qualified units, both outputs exactly equal,256 baseline and256 candidate calls, the published summary and standalone matched-reference audit, the reviewed report source bytes, source pin `ee701ff6d50bebc16af07a46027e72c11c4f8f4f6a9ae5b429dbf957a7e3cdd3`, source controller revision `25474ebdbd01a0231c170d86dc3f38d459a7d8dc` and all11 controller files. Build manifest `eddb89e54b61fe50b704a43f93498f8b21ce471c0bd2a58487cba5d7136fa69b` and source identity `3131195968629d657a5f62a85492a63e2d542a8334e2f525e05d4857dc7b5067` must match. The qualification contract authenticates the original C build and permits only its candidate-inclusive source-identity field to differ; the C ELF stays unchanged.

The published summary SHA256 is `1792d13e1df2879b1bec7d409b9fca514841b7b78e4223b04f1f8b8aad69384a`, matched audit SHA256 is `cb3adc24b9c87e0ec5ef99356be7402898255348a1e0cc65b1cac68e9177361c`, and reviewed reporter SHA256 is `7bc1d11ad99fb9fc02fc4d0c420cfda1b64ff211df33f71c2976412bb73dfc13`. The actual unique candidate identity is four warps, 56 registers, zero spills, PTX SHA256 `ac601b1dd41c57f847889a55345f36456d15fd89bb81fe0443a89ae06a3d7410` and cubin SHA256 `495862213228f5dc88854ae3b31d76e86f38dd6f77e0843e368d053b2cf12873`. Every qualification unit must retain this identity, and the performance runtime must match it before timing. Missing or altered metadata must fail before imports. Legacy transport argument names `ablation_summary`, `matched_audit` and proof label `ablation_pin_sha256` are compatibility labels referring only to this new four-warp qualification. They do not authorize an older eight-warp result.

## Unchanged workload and memory

Use rows2048, width4096, BF16 and epsilon1e-6. Allocate four full output tensors (X/R for each implementation), each18 GiB, for72 GiB constant persistent output storage. Active pool sizes are1,64 and1152 slots. Both implementations retain disjoint storage; only one is active in each timed period. Keep immutable shared source X/R (32 MiB), one shared BF16 weight (8 KiB), and a fresh current-C reference (32 MiB). Every active slot receives the same source values for that seed.

Each graph has1152 serial reset-plus-normalization pairs,2304 kernel nodes, one CUDA stream. Pair i uses slot i modulo P. The unchanged integer bit-copy reset executes with8 warps; the candidate executes with4 physical warps. Their artifacts are collected by a local bounded metadata reader so the qualification helper's4-warp candidate check is never applied to reset8. Reset operates on one8,388,608-element slot at a time; no whole-pool32-bit index is used. Reset before every normalization removes accumulating recurrence.

Require at least72 GiB +4 GiB reserve +64 MiB source/reference +8 KiB weight free before allocation, then at least4 GiB free after all captures. No automatic shrink. Inspect actual graph nodes/edges/types via an already-loaded non-stub libcudart handle; require2304 kernel nodes and a single2303-edge chain with identical backend topology. Preserve actual API status and artifacts. OOM, unexpected binary/resources, topology or runtime errors stop the unit and preserve the checkpoint.

Before and after every measured block, compare both outputs of every active slot in both implementations against a fresh current-C reference. Require zero bit mismatches, immutable source/weight hashes and unchanged disjoint pointers. Comparison temporaries stay within64 MiB even on mismatch; never clone/hash the full72 GiB pool. Failed timing observations remain ineligible evidence and are not used for performance admission.

## Pilot and held-out schedule

Pilot seed7100: five samples of exactly one R8 burst for each A/B × P1/64/1152 condition. Compute each condition's median actual CUDA-event and wall duration. Set B = ceil(30 / minimum median R8 CUDA-event seconds), and require B × maximum median R8 wall seconds <=90. Publish the positively closed pilot and freeze all six condition medians/projections in an external immutable TIMING_PIN before held-out execution. Pilot samples are calibration evidence, not held-out results.

| Seed | Pool order | Backend order |
| ---: | --- | --- |
|7101|1,64,1152|ABBA|
|7102|64,1152,1|BAAB|
|7103|1152,1,64|ABBA|
|7104|1,1152,64|BAAB|
|7105|1152,64,1|ABBA|
|7106|64,1,1152|BAAB|

The18 units contain72 periods. Every period runs the same frozen B bursts ×8 graph replays, with blocking end events, both events and replays on the same current stream. Work is8B×1152 reset calls and normalization calls. Calling-thread CPU covers the whole replay loop including inter-burst bookkeeping. Unit deadline900 seconds plus30-second supervisor cleanup remains unchanged.

Keep the original threaded1-second NVML method unchanged. Preserve raw valid/partial/error/unavailable samples, actual timestamp gaps, query envelopes and incomplete coverage; do not repair or interpolate samples. Missing telemetry does not reject a numerical/timing unit, but complete telemetry remains necessary for an engineering recommendation.

## Interpretation

Report all six paired B/A wall and CUDA-event throughput ratios per pool, using median of the two period rates per backend. A chosen engineering recommendation requires both ratios >=1.05 for every seed, exactness, fixed headroom and complete telemetry. No confidence interval or independent-sample claim is planned. The16 modeled X/R bytes per element exclude weights, cache effects and additional C rereads and are not measured DRAM traffic.

This is a synthetic repeated-source reset-plus-normalization composite, not isolated operator latency or production-engine behavior. The direct comparison is four-warp candidate versus current C. Similar methods in an earlier eight-warp study do not establish a cross-study causal effect of warp count. Pausing takes effect after an atomic unit; a local disconnect never launches the next unit.
