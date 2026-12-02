# Backend adapter and capture boundary

`experiments/packing-three-way/adapters.py` is an import-inert contract layer.
It accepts explicitly injected operator/launcher callables and does not import
the current qualification modules, Torch, Triton, native extensions, or device
libraries. The qualified C++ operation is wrapped with epsilon `1e-6` and must
return `None`. The two original Triton launchers must return compiled objects;
their warp/register/spill/cubin identity is checked separately for four and
two warps.

The capture validator requires the same two full-output tensor objects in the
same order for all timed backends, and a disjoint untimed reference pair. It
checks full tensor capacity and non-overlapping address ranges. The snapshot
validator requires separate 2048-row comparisons for each backend, preserved
1536-row tails, active-prefix reset evidence, and unchanged source/pointer
snapshots before and after each period. Actual captured graph pointers and
output comparisons are recorded by the GPU runtime.

`preparation.prepare()` authenticates the registered plan, source pin, full
current-C parent input inventory, both qualification packages, C++ ELF, and
H100 identity before the runtime can import CUDA-capable code. The public
one-unit supervisor holds the shared GPU lock before the worker begins. The
runtime then checks compiled codegen, exact common output bindings, graph
metadata, full-row outputs and tails, memory headroom, and per-period telemetry.

The source PR remains `registered: false`, so this runtime code cannot yet
allocate or submit a GPU unit. Earlier CPU preflight receipts are limited to
their recorded snapshots; they do not count as source registration, numerical,
graph, headroom, telemetry, or performance evidence.
