# Host-side timing: primary-source note

Scope: methods context for the registered wait-policy × replay-grouping confirmation; literature intake, not result interpretation.

Version/provenance checked: **2026-11-30 UTC**. The observed study stack is PyTorch 2.7.1+cu128. The PyTorch 2.7 docs and v2.7.1 source below are version-matched references; Python and CUDA Graph/benchmark materials are methodological context, not evidence of the installed stack.

Study-status statements below refer to data snapshot `a2d11f15d6f4902923a746aa7fd656199879f10c`, after seed 6401 completed. See the [collection report](../results/wait-replay-factorial/REPORT.md) for later coverage and decisions.

## What the primary sources establish

1. **The native flag has a specific, bounded meaning.** CUDA Runtime API 12.8 §6.6 says `cudaEventBlockingSync` makes the calling CPU thread block when it calls `cudaEventSynchronize`; without the flag, that call busy-waits (lines 275–297, 513–529). PyTorch 2.7’s [`torch.cuda.Event`](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Event.html) documents `blocking=False` by default and says `True` makes `wait()` blocking (lines 29–43). In the exact [PyTorch v2.7.1 `Event.cpp`](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/cuda/Event.cpp#L16-L49), the Boolean is parsed and mapped to `cudaEventBlockingSync` (lines 16–49); its [`wait` entrypoint calls `CUDAEvent.block(stream)`, while `synchronize` calls `CUDAEvent.synchronize()`](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/cuda/Event.cpp#L126-L157). Keep these paths distinct: CUDA’s host-thread spin/block statement is specifically about `cudaEventSynchronize`, and the PyTorch `wait` method is a stream wait. In this study, the registered per-constructor request log verifies which Python kwargs were requested; the tagged source verifies their intended native flag mapping. Neither is a direct trace of the realized driver scheduling mechanism or a measurement of CPU saved.

2. **Elapsed time and CPU consumption are different quantities.** Python’s [`time` reference](https://docs.python.org/3/library/time.html#time.thread_time) defines `perf_counter_ns` as high-resolution elapsed time including sleep (lines 183–200), `thread_time_ns` as current-thread user+system CPU time excluding sleep (lines 407–422), and `process_time_ns` as process-wide CPU time excluding sleep (lines 202–215). Thus a wall-minus-thread-CPU gap is elapsed time not charged as this thread’s CPU; by itself it does not classify that interval as blocked, descheduled, or waiting on a particular subsystem. The plan’s separate wall, thread, and process clocks match these distinctions.

3. **CUDA Graph replay is already a host-overhead technique.** NVIDIA’s *CUDA Programming Guide*, §4.2, explains that graphs amortize setup/launch costs and can be replayed with little overhead (lines 60–63). PyTorch’s [CUDA Graphs guide](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/), “Why CUDA graphs?” (lines 79–83), describes replay as one `cudaGraphLaunch` call that skips Python/C++/driver argument setup and dispatch. The present plan retains this captured graph and its graph-launch calls per normalized row; R changes replay grouping and the control/synchronization cadence. Therefore any measured CPU difference is workload/protocol behavior over the combined queue and wait trajectory, not evidence of a new graph algorithm.

4. **Benchmark windows and synchronization are method choices.** PyTorch 2.7’s [`torch.utils.benchmark`](https://docs.pytorch.org/docs/2.7/benchmark_utils.html) explicitly synchronizes asynchronous CUDA functions when needed and recommends replicates because run-to-run variation matters (Timer, lines 27–43). Its `blocked_autorange` discussion says CUDA synchronization has nontrivial cost and describes amortizing timer overhead (lines 128–147). That is useful precedent for reporting whole-window clocks and matched repeats, but it is not this study’s estimator or workload.

## Boundary between prior knowledge and this study

The frozen protocol registers a **prospective operational test**: for each seed/backend, D/A thread-CPU ns per normalized row ≤0.50 and wall and CUDA-event throughput each ≥0.99, with a prespecified interaction. These are acceptance criteria, not literature facts. At this checkpoint, first-seed (6401) outcomes are available; 4/16 timing units have completed. Do not turn one seed into an overall all-seed decision or a general claim. Qualification/measurement boundaries and separation from earlier instrumented studies are specified in [PLAN.md](../experiments/wait-replay-factorial/PLAN.md) and the [evidence map](host-timing-evidence-map.md).

CPU reduction from setting a long-established synchronization flag alone is **not algorithmic novelty**: the flag selects a documented host waiting policy, and lower calling-thread CPU is the expected kind of operational effect. Novelty, if ultimately supported, would need to reside in a carefully bounded empirical characterization (for example, the workload-specific interaction of replay grouping and wait policy under matched throughput constraints), not the flag or a claimed new scheduler behavior. Even that framing depends on all registered seeds/backends, full evidence audit, and close-prior-work review. A hardware-counter mechanism is outside this note; issue [#36](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/36) records the `ERR_NVGPUCTRPERM` constraint.

## Unresolved claims / appropriate framing

- Unresolved: whether the registered CPU and throughput bars pass across all four seeds and both backends; whether the interaction is consistent; whether results generalize beyond this H100, software stack, shape, and graph workload.
- Suitable paper framing: **a controlled benchmark-methods/empirical characterization** of a wait-policy × replay-grouping interaction, reporting clock definitions and queue-control limits. A narrow systems-performance case study is possible if the complete factorial supports it. Avoid claiming an algorithm, universal CPU saving, driver/scheduler causation, or a hardware-counter explanation.

## Primary references

- NVIDIA, [CUDA Runtime API 12.8 §6.6, Event Management](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-runtime-api/group__CUDART__EVENT.html), `cudaEventCreateWithFlags` and `cudaEventSynchronize`.
- PyTorch, [`torch.cuda.Event` 2.7 API](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Event.html), constructor, `synchronize`, and `wait`.
- PyTorch, [v2.7.1 `torch/csrc/cuda/Event.cpp`](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/cuda/Event.cpp#L16-L49), Boolean-to-native-flag mapping and wait/synchronize entrypoints.
- Python, [`time` module reference](https://docs.python.org/3/library/time.html), `perf_counter_ns`, `thread_time_ns`, and `process_time_ns`.
- NVIDIA, [CUDA Programming Guide §4.2, CUDA Graphs](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/cuda-graphs.html).
- PyTorch, [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/), “Why CUDA graphs?”.
- PyTorch, [`torch.utils.benchmark` 2.7](https://docs.pytorch.org/docs/2.7/benchmark_utils.html), Timer and `blocked_autorange` methodology.
