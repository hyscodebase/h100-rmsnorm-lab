# Current vLLM C Reset-plus-Normalization Pipeline

This registered study measures composite graph throughput for resetting BF16 input/residual buffers and running the current `_C::fused_add_rms_norm` operator. Issue #88 and the registration metadata bind the published positive rounding-ablation summary, matched-reference audit, build/source identity, and reviewed H100 identity. Runtime admission additionally requires the external literal nine-file PIPELINE_PIN and actual CPU preparation on the H100. Registration alone is not a GPU result.

## Fixed workload and memory

Use rows 2,048, width 4,096, BF16, epsilon `1e-6`, one CUDA stream, and 1,152 reset-plus-normalization pairs per captured graph. Compare the same reviewed late-rounding candidate bytes with the unchanged current C extension bytes. Pool sizes are 1, 64 and 1,152 slots. Each slot has 2,048×4,096 elements. Allocate four full-size output tensors once (X/R for each implementation), each 18 GiB, for a constant 72 GiB total across all conditions; only one implementation is active in any timed period. Do not automatically reduce pool size if memory/headroom gates fail.

Keep immutable `SRC_X` and `SRC_R` tensors (32 MiB total) and one shared BF16 weight (8 KiB). Every pair resets its selected X/R slot from those immutable sources before normalization; no pair consumes the previous pair's output. Slot offsets are computed per slot (8,388,608 elements) to avoid 32-bit whole-pool indexing. Each graph contains 1,152 pairs; expected topology is 2,304 kernel nodes, one reset and one normalization node per pair. Preserve CUDA graph metadata and verify actual node/edge counts through a non-loading libcudart handle when supported; abort the pilot if counts or node types violate the frozen topology. Static source launches and observed graph geometry are reported separately.

Before allocating the four pools require at least 72 GiB plus a 4 GiB reserve and 64 MiB for immutable inputs/reference and 8 KiB for weight (76 GiB + 64 MiB + 8 KiB free); after capture require at least 4 GiB free. A failed exactness, allocation, capture, graph-topology or headroom check stops collection and preserves evidence. Never shrink pools silently. Keep graph objects alive for metadata inspection. Chunk exact-output comparisons so temporary storage stays below 64 MiB; compare both outputs for every active slot against a fresh current-C reference computed from immutable sources. Verify source/weight hashes and pointer invariants before and after each period without cloning or CPU-hashing the full 72 GiB.

## Pilot and held-out design

Pilot seed is 6600 across both implementations and all three pools. For each of the six backend/pool conditions, collect five samples of one burst, each burst containing exactly eight graph replays (R8), with both wall and CUDA-event durations. Set the fixed burst count to `ceil(30 / minimum condition median CUDA-event seconds)` and require that count times the maximum condition median wall seconds be at most 90 seconds. Freeze all six condition medians and the projected wall/event times in the immutable timing pin before held-out timing. Each held-out period performs the frozen burst count times eight graph replays.

Use six fresh held-out seeds, 6601–6606, and all six pool permutations once:

| Seed | Pool order | Backend order |
|---:|---|---|
| 6601 | 1, 64, 1,152 | ABBA |
| 6602 | 64, 1,152, 1 | BAAB |
| 6603 | 1,152, 1, 64 | ABBA |
| 6604 | 1, 1,152, 64 | BAAB |
| 6605 | 1,152, 64, 1 | ABBA |
| 6606 | 64, 1, 1,152 | BAAB |

This is 18 seed/pool units, four periods per unit, 72 periods total. Each period uses identical fixed replay work and a blocking CUDA end event. Report reset-plus-normalization calls/s and rows/s using both wall time and summed CUDA event time; CPU time includes the calling-thread replay loop and inter-burst bookkeeping. Attempt 1-second NVML utilization, power, memory and temperature sampling. Preserve valid, partial, failed, or unavailable sample status and reasons; telemetry unavailability does not invalidate a timing unit, but an engineering recommendation requires complete telemetry.

## Outcomes and limits

Primary summaries are the six paired throughput ratios per pool and the largest-pool versus one-slot contrast. Any engineering recommendation requires exactness at every stage, complete telemetry/headroom and at least 5% gain in both wall and CUDA-event composite throughput for all six seeds at that pool. This is not an isolated normalization-latency or default-engine study. Modeled X/R traffic is 16 bytes per element and excludes weights and extra implementation rereads; it is not measured DRAM bandwidth. No hardware-counter causal L2/HBM claim is in scope.

The runtime gate requires the reviewed all-16-unit positive rounding-ablation publication, its matched predecessor audit with `all_matched=true`, the exact ablation controller/build/source pins and matching H100 UUID/driver. The immutable pipeline source pin is external to the plan to avoid self-reference. Held-out timing remains disabled until a positively closed pilot is published and its external TIMING_PIN is validated.
