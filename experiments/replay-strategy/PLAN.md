# Replay grouping with blocking host event waits

This prospective study compares replay groups of 1, 8 and 32 under the same requested blocking timed end-event flag. The conditional reference is R32 blocking. The captured projection-chain graphs, input tensors, residual kernel binaries and output checks remain the historical ones. The experiment changes grouping, the queue-depth trajectory and control-event/synchronization frequency together.

## Frozen conditions

Use BF16 input rows 1,536 and 3,328 at width 4,096 on the recorded H100. Each captured graph contains 32 independent projection-chain pairs. Keep eight streams and their original stream dependencies, two backend orders, original warm-up and four measured periods of at least 24 seconds. Both fused and tuned split residual paths use the same instrumentation and requested blocking end event.

For a burst with group R, the GPU receives 8 × R graph launches and processes 8 × R × 32 × rows normalized rows. A period with B bursts therefore completes B × 8 × R graphs. The graph-launch count per normalized row is 1 / (32 × rows) for every arm. The burst has two control-event records, eight stream-completion event records and one host end-event synchronization. These frequencies per normalized row change with R.

The historical benchmark templates are frozen at `86988d5a23eba930d29f92610b1b46c10fff9508`. The five-stage instrumentation template is frozen at `b233e92c1adfd95905c7e3cee84623ef7d4253e2`. The new wrapper explicitly records replay_contract in addition to the existing GEMM contract, because the historical GEMM contract omits replay grouping. Both the executing unit and CPU verifier apply R in a scoped context and restore the previous count after use.

## Qualification exercises the selected group

Use fresh qualification seed 6300 for all six shape/group conditions. The historical numerical graph check explicitly requests one replay. During that qualification check, the wrapper executes the selected R and records the requested and executed counts, backend, stream count, normalized work and returned CUDA-event duration. The subsequent four-output and immutable-input checks are retained, and each probe is linked by SHA-256 to its recorded backend graph checks.

Every replay reads the immutable activation and residual sources and overwrites the projection/intermediate/output buffers. The captured graph construction remains the same. Each timing unit repeats the normal numerical and captured-binary checks before timing and all four output/input checks after timing. A failed gate stops collection. [Frozen graph construction and output checks](https://github.com/hyscodebase/h100-rmsnorm-lab/blob/86988d5a23eba930d29f92610b1b46c10fff9508/experiments/rmsnorm-residual/vllm/projection_chain_run.py)

Use fresh timing seeds 6301, 6302 and 6303. Each runs all six conditions in three rounds, interleaving the two shapes in each round. For fixed shape index j, seed index i and round index k, select replay index (i + j + k) modulo 3 from R1, R8 and R32. Reverse shape order when (i + k) is odd. Each shape therefore places every replay group first, middle and last once across the three seeds. Each unit retains both original backend orders. The exact six qualifications and eighteen timing units are fixed in plan.json.

## Chosen operational screen

For R1 and R8 separately, compare every shape/seed/backend with its matched R32 blocking result. Main-thread CPU per normalized row is the sum of thread CPU seconds in measured burst traces divided by the sum of normalized rows in that backend's two measured periods. Preserve process CPU separately.

A candidate passes for one shape only if, for both backends in all three complete timing seeds, its measured-burst thread CPU per row is at most 50% of R32 blocking and its wall-throughput and coordinated CUDA-event throughput are each at least 99% of R32 blocking. These are chosen practical criteria. Three seeds provide a bounded robustness screen. Every accepted or failed result, partial seed and missing condition remains visible.

Report absolute rates, paired ratios, backend orders, stage distributions, wall/event differences, resource counters and NVML observations with coverage. The comparisons cover these workloads and this software/device stack. Host stages overlap device execution. The measurements do not isolate queue depth from synchronization frequency. A combined comparison against default spin waiting would require its own registered confirmation.

## Finite queue and stop behavior

The user authorized continued checkpoints until they request a stop. This study has no global deadline and contains six qualifications and eighteen timing units. One process at a time holds the existing shared GPU lock. Each remote unit has a 700-second limit, source- and mode-specific durable cache, original producing/closing receipts and bounded transport recovery.

`python3 experiments/replay-strategy/campaign.py --pause` stops new submissions after the active checkpoint saves. `--resume` validates saved results and continues the first missing unit. After the finite queue, review all results before registering another experiment. Original records from prior studies retain their original grouping and source identities.

[PyTorch 2.7 CUDA events](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Event.html) · [PyTorch 2.7.1 flag binding](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/cuda/Event.cpp#L44-L48) · [CUDA 12.8.1 event synchronization](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-runtime-api/group__CUDART__EVENT.html)
