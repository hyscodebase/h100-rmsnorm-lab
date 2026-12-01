# Collector and clock scope

The frozen `runtime._measure` collector loop is Python. Each of78 groups calls `CUDAGraph.replay` eight times, records coordinated CUDA start/end events on the same current stream, and waits on a blocking CUDA end event. Earlier preparation references to a native blocking collector mean the native CUDA wait beneath this API; this study does not use the separate earlier C++ collector loop. No implementation changed to make this clarification.

CUDA-event seconds sum the78 measured intervals. Wall/thread/process CPU clocks cover the collector loop including inter-burst bookkeeping, excluding validation, capture and outer checkpoint work. Every raw burst and the original source pin remain available. Native refers to actual H100 execution or CUDA event semantics, not proof that the surrounding Python loop is implemented in C++.

NVML values are period-bounded points with query envelopes and availability status; gaps and overruns remain in raw data. Power points are not integrated energy savings. Point inventories do not establish continuous exclusivity or generic PID mapping. The energy-attribution limitations remain separate from this paired reset-plus-normalization throughput comparison.
