# Three-backend experiment source status

Status: implementation and evidence gates are being completed. H100 execution
remains blocked while `design.json` is unregistered or lacks a published
source pin and closed qualification inputs.

`protocol.py` defines common output roles for four full 18 GiB tensors, with
one ordered timed pair shared by the C++ operator and both original Triton
implementations. The separate untimed C++ reference pair supports full-row
checks and tail-preservation checks. The prospective protocol also freezes the
nine-condition pilot, six-period ordering, one-second telemetry coverage, and
three matched performance comparisons.

The validators, adapters, and runtime are source code only until their
prerequisite publications and source pin are verified on the H100 host. No
hardware result is claimed here. Execution requires the complete published
18/144 current-C parent, both positive original-kernel qualifications, one
matching C++ ELF and H100 identity, a fresh positive pilot, and its timing pin.

The public supervisor launches one unit at a time under the shared GPU lock.
It keeps a finite timeout, writes durable checkpoints, preserves partial
records, and does not automatically retry an interrupted unit. The full 72
GiB output allocation is fixed; it is not reduced to fit available memory.

The earlier 32-test adapter receipt is historical. Its source bytes remain
under `results/packing-three-way/adapters-preflight/historical-source/32-tests/`.
The corrected adapter hardening receipt applies only to its recorded source
snapshot and does not establish runtime, graph, numerical, or H100 evidence.
