# Pre-registration engineering review

This is an unregistered conditional draft. The provisional 3,328-row R8 choice
is a placeholder. `registered=false`, the selection state is provisional, and
the three review identifiers are null. No GPU qualification, timing record or
scientific export exists for this study.

Separate automated model reviews checked the measurement hooks and activation
path. These are model reviews, not human reviews. The coordinating agent also
ran the checks below.

## CPU verification

```sh
python3 -m unittest discover -s experiments/wait-replay-factorial -p 'test_*.py'
python3 experiments/wait-replay-factorial/report_smoke.py
```

All 20 controller regressions passed. They include a temporary transport tree
built from the literal 59 historical Git blobs and the six new controller
files. Fake CUDA objects and clocks exercise the original burst, enqueue and
collector methods, selected-R qualification routing, restoration, work counts
and 60-second stopping rules. These are CPU checks and do not establish GPU
numerical correctness or performance.

The report smoke uses fabricated records only inside a temporary directory.
Selection verification and the full historical scientific validator are
explicitly stubbed in that fixture. Actual configuration and CPU-envelope
checks run. It checks known D/A and interaction arithmetic, expected export
counts, missing arms, separate criterion failures, zero denominators, duplicate
estimates, tampering and pause/resume/closed reconstruction. No fabricated
measurement files are copied into the repository.

The native report command currently refuses the unregistered plan before it
reads a source pin or creates scientific exports. A native, source-pinned
report audit is still required after finalization.

## Review changes

The first review found that two state flags could otherwise enable a plan
without reviewed selection evidence. Activation now requires an immutable
prior-results publication commit and exact summary/primary hashes. Local
validation compares all three prior exports with their Git blobs, checks the
complete prior matrix and recomputes the largest passing candidate, R8 before
R1, with explicit omission of shapes without a passing candidate. That
publication commit is distinct from the prior measurement controller.

The next review found that updating selected shapes could leave a stale timing
queue. Preflight now validates the exact qualification/timing grid, duplicates,
unknown or optional jobs and each shape's declared Williams order before
selection checks, source checks, locks or dispatch. A regression proves a stale
one-shape queue is rejected when the plan selects two shapes.

The implementation uses the original burst body and collects CPU counters at
window boundaries. Inner counters cover the historical collector call,
including its loop bookkeeping. Cgroup reads and outer metadata have their own
wrapper counters. Per-burst CPU and stage values are uncollected. The child
and transport limits are 1,000 and 1,060 seconds.

## Before GPU activation

Finish and independently audit the current eighteen-timing replay study.
Publish its reviewed results at an immutable Git commit, derive the exact
selection and queue from the complete evidence, and register the resulting
protocol. Populate the real review identifiers, freeze and publish the six
controller files, create their source pin and run the native CPU/source/report
checks. Only then collect fresh GPU qualifications and timing records.

The proposed D/A screen and interaction describe this synthetic workload on
the recorded H100 stack. The plan does not identify a scheduler or driver
mechanism or promise that a candidate will pass.
