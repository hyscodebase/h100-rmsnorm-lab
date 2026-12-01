# Controlled CUDA-context lifecycle qualification

State: **inconclusive**. Observed contexts: 1/3.

This audit compares preserved source/pin/record/transport/artifact bytes locally. It does not fetch publication Git objects, execute subprocesses, construct NVML clients or replay GPU work.

A passing result requires all three controlled creation/allocation/work/teardown trials, raw native-buffer singleton process observations, actual graph/binary/canary evidence and complete child cleanup. It supports behavioral coupling of a device process row to these controlled contexts. It does not establish generic PID namespace equivalence or attribution under arbitrary co-tenancy. Resource observations are points, and selected canaries are not full-buffer hashes.

- Context 0: allocation 25769803776 bytes; known fixed work completed=False; restored=False.
