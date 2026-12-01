# Native context-lifecycle diagnostic: stopped before primary work

The once-only registered unit ran on December 1, 2026, 14:16:03–14:16:13 KST. It closed **inconclusive, supervisor rc3**, after its first24GiB child reached READY. No48/72GiB child started and no4096-fill primary window was replayed. The24GiB initialization fill completed and16 selected large-address canaries passed; this is not zero GPU work.

The first active process XML query returned rc0 and the pinned UUID/driver. Its sole process row reported PID3420814, typeC,25252MiB, and an empty `<process_name />`. The strict registered parser requires a nonempty name and rejected that row. The row's existence and memory do not establish lifecycle association: the required pre/work/post/restore sequence never completed. No energy, performance, bandwidth or generic PID-translation conclusion follows.

The child local PID was3137474. Its CUDA graph contained64 kernel nodes/63 edges. Actual Triton codegen:8 warps,34 registers,0 spills, cubin SHA25683d99c7b5a3f7814d81a7bc44f268fe72675eb7eb1d12cbcc81fe02184806364. Selected initialization canaries are not a full-buffer readback/hash; graph capture alone does not execute4096 fills.

The observer never imported Torch/Triton. At failure it killed and waited for its own child (returncode−9). The public supervisor confirmed an empty process group, no leftover descendants and no timeout/signal. A separate post-closure read-only XML point showed no process rows; it is not the missing registered within15s teardown sequence and cannot qualify this unit.

The unavailable process sample still retained scalar resources:27,079,737,344 bytes device memory,5% utilization,119.785W at one point. These are neither interval averages nor sustained-load evidence. Two earlier empty inventories and this failed active query are all retained.

Mac final auxiliary suite:41 passed/1 Linux-only skip (42 total). Before GPU submission, the actual H100 Linux CPU source/lifecycle suite passed41/41 with no CUDA runtime imports. An auxiliary reporter-only owner-annotation consistency check was added after closure; the eight execution controllers and source pin did not change.

Keep this failed unit and its source unchanged. A future, separately registered version may represent an explicitly empty name as unavailable metadata while testing singleton PID/type/memory and complete creation/work/teardown coupling. It must bind this failure and cannot retroactively qualify this record, resume the old energy study, or assume arbitrary co-tenancy attribution.
