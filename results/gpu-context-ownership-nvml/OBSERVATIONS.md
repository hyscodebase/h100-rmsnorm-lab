# Direct process-buffer diagnostic: third pre-work sampler timed out

The once-only unit ran December1,2026 at14:42:05–14:42:30 KST. It closed **inconclusive rc3**. The first24GiB child completed one initialization fill, selected canaries and a64-node graph. Two pre-work samplers returned the same reported compute PID3461766 (child local PID3140766),26,478,641,152bytes process memory, zero graphics and zero MPS rows. Original64-entry buffers, statuses, identities and sampler stdout remain preserved. Their full query envelopes were0.35518s and0.35894s.

The third pre-work sampler exceeded5s (whole envelope5.02484s), with no partial stdout/stderr. This sampler includes interpreter startup, CPU source/prerequisite Git checks, NVML initialization, identity/resource calls and three inventory APIs. No per-phase checkpoint exists, so this record does **not** locate the delay specifically inside a native NVML API or establish its cause. The failure is the bounded sampler process as a whole.

GO was never sent. No4096-fill primary replay window,48GiB child or72GiB child started. Initialization/capture did use CUDA; this is not zero GPU work. The child was killed/waited (−9), and the supervisor closed with group_empty=true, no descendants, no unit timeout or signal. This does not supply the missing registered post-work/restoration evidence. The observer never imported Torch/Triton. No lifecycle association, energy, performance, bandwidth or generic PID-translation claim follows.

Actual Linux CPU46/46 passed before GPU, including C header/prototype/layout checks and idle full-buffer feature calls. Mac45passed/1Linux-onlyskip. ABI preparation is not GPU qualification. Both previous context failures and the strict energy rejection remain unchanged.

Keep unresolved sampler-delay attribution as a separate measurement issue. Further energy comparisons require a defensible complete attribution protocol. Continue kernel research through the already established correctness/composite-throughput path, beginning with a separately registered two-physical-warp candidate; do not relabel this diagnostic as passed or repeatedly relax its bounds.
