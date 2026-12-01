# GPU context owner lifecycle qualification

Executable registration status is recorded in `plan.json`; native execution requires `registered=true`, a separately published literal source pin, and source/environment admission. Phase evidence is recorded under `results/gpu-context-ownership-v2`. The existing energy experiment retains its strict PID guard and its first closed seed 7301 remains an `energy_inconclusive` record. This separate diagnostic asks whether one NVIDIA-reported compute-process row follows a uniquely launched child CUDA context through creation, known allocations, work, and teardown.

## Question and claim boundary

The existing observer PID and reported NVML PID differed. NVIDIA documents process IDs and GPU-memory rows but does not document a host/container PID translation rule. Linux exposes namespace PID hierarchies through `NSpid`; it does not make a particular NVML PID equivalent to the observer's local PID. This diagnostic therefore tests a narrow, behavioral relationship. It does not test or establish a general PID mapping.

One supervised unit uses the pinned H100 UUID and driver, under the shared lock. The observer is NVML-only and does not import PyTorch. It first records two empty process inventories. It then launches three distinct children sequentially, with contiguous CUDA `uint8` allocations of 24, 48, and 72 GiB. Each child records its local PID, `NSpid`, PID-namespace inode, `/proc` start-time ticks, nonce, GPU UUID, driver, and allocation facts. With the pinned PyTorch 2.14.0+cu126, CUDA 12.6, and Triton 3.8.0 stack, it creates a CUDA graph containing exactly 64 serial dedicated Triton full-buffer fill nodes, replays the graph 64 times, synchronizes, and holds the allocation until the observer has collected the post-work samples. Each fill kernel uses int64 offsets and persistent grid-stride traversal so a 24–72 GiB allocation is covered by one graph node without int32 indexing or node splitting.

For each child, record two empty inventories before launch; after child-ready, collect at least three stable singleton `C` process rows before, during, and after its known work, with samples at least 500 ms apart. The same NVML PID and process name must appear throughout that context. NVML per-process memory must be at least the requested allocation and no more than 3 GiB above it; each successive allocation must increase the reported per-process value by at least 20 GiB. MPS, graphics, other, extra, changing, or unavailable process rows fail closed. Require three different reported PIDs across the three child lifetimes.

After each child exits and is reaped, collect two empty process inventories and require device-used memory to return within 1 GiB of the pre-context baseline within 15 seconds. No child may run longer than 300 seconds; the supervised unit deadline is 1200 seconds with 30 seconds reserved for cleanup. Require at least 81,671,495,680 bytes free before starting the 72 GiB sequence, plus at least 4 GiB free before each allocation and after graph capture. If any context is ambiguous or fails a gate, preserve the partial evidence, mark the unit inconclusive, and stop. Do not retry or continue with later contexts.

## Evidence interpretation

A pass supports only this statement: on the recorded device, driver, and software stack, the sole observed NVML compute-process row tracked each of three unique child-owned CUDA contexts through initialization, allocations of increasing size, known GPU work, and process exit. It does not establish NVML-to-host PID translation, attribution with co-tenancy, or identity for arbitrary workloads. Point samples can miss short-lived external contexts. CUDA-context and allocator overhead are included in per-process memory; memory is not expected to equal the allocation exactly.

This is a lifecycle diagnostic, not an energy or performance experiment. It has no throughput, power, or energy decision rule. It reports no kernel benchmark result.

## Registration prerequisites

Before any GPU execution, separately publish and review the external source pin containing literal controller hashes. Freeze the H100 UUID/driver and immutable prior energy artifacts in `plan.json`; keep the source pin's own digest outside that plan to avoid a hash cycle. The parent-study prerequisite is the first held-out unit only: seed 7301, `energy_inconclusive`, closed with return code 3, no primary timed/replay work performed, and the recorded `resource_process_before` PID mismatch. Its setup, allocation, graph capture, and pre-validation did use CUDA; this diagnostic does not misstate that as “no GPU work.” The associated published pilot and its hashes are also frozen as context. A missing or changed prerequisite, unbound registration value, source hash mismatch, nonempty initial GPU process inventory, or absent H100/driver identity must refuse execution.

## Method sources

- [NVIDIA NVML device process queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html): compute-process listing, per-process GPU memory, and dynamic-list caveat.
- [NVIDIA `nvidia-smi` documentation](https://docs.nvidia.com/deploy/nvidia-smi/): process PID, type, name, and GPU-memory fields; process-type distinctions.
- [Linux kernel `/proc` documentation](https://docs.kernel.org/filesystems/proc.html): `NSpid` records the descendant namespace PID hierarchy.

## Separately registered v2: explicit name unavailability

Follows strict-name DATA65e032a61ec1e8aa96cb91c85d152ce356854270 / record4ef7d811e313ae6a48e22eda31110670e9775361e7c46be1fb98370f92d2ea3c, where a real singletonC row had a present but empty process_name element. That original failed unit stays frozen. V2 changes only handling of explicitly empty names and adds this prerequisite. It preserves an empty string; it never substitutes a local name or equates host/container PIDs. A missing element remains invalid. The exact name string (including blank), reported PID and typeC must remain stable. Visible MPS names/types are rejected; for an empty name, name-based MPS exclusion cannot be established. All allocation/work/sample/teardown bounds above remain required. A pass remains behavioral coupling in this controlled sequence only.
