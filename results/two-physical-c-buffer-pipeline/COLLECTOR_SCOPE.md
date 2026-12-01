# Collector and clock scope

The frozen `runtime._measure` collector loop is Python. Each of78 groups calls `CUDAGraph.replay` eight times, records coordinated CUDA start/end events on the same current stream, and waits on a blocking CUDA end event. Earlier preparation references to a native blocking collector mean the native CUDA wait beneath this API; this study does not use the separate earlier C++ collector loop. No implementation changed to make this clarification.

CUDA-event seconds sum the78 measured intervals. Wall/thread/process CPU clocks cover the collector loop including inter-burst bookkeeping, excluding validation, capture and outer checkpoint work. Every raw burst and the original source pin remain available. Native refers to actual H100 execution or CUDA event semantics, not proof that the surrounding Python loop is implemented in C++.

NVML values are period-bounded points with query envelopes and availability status; gaps and overruns remain in raw data. Power points are not integrated energy savings. Point inventories do not establish continuous exclusivity or generic PID mapping. The energy-attribution limitations remain separate from this paired reset-plus-normalization throughput comparison.

## Frozen-plan transcription erratum

The frozen PLAN.md workload paragraph accidentally says the candidate executes with4 physical warps. Its title, fixed-comparison paragraph, executable plan.json, pinned two-packing source, qualified identity and every actual compiled record require and show2 physical warps (96 registers,0 spills). Reset is independently8 warps. The frozen document/controller bytes are retained unchanged; no candidate or measured work was changed to repair this prose typo.
