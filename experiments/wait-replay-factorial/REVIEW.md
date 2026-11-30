# Pre-registration engineering review

This records the historical pre-registration review at commit
`998e2f96d4c19100855756af55868f66e41f1af3`. At that revision the conditional
draft was unregistered, its provisional 3,328-row R8 choice was a placeholder,
and its three review identifiers were null. No GPU qualification, timing record
or scientific export existed for this study at that point. Later activation
must be assessed from the subsequent plan, source pin and result receipts.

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


## Portable selection finalizer

After publishing and independently verifying the complete prior replay results,
run this with the immutable results commit available in this clone:

```sh
python3 experiments/wait-replay-factorial/finalize_selection.py --reviewed-commit <40-hex-results-commit>
```

The default is a dry run that prints the validated candidate plan. The tool first
runs the prior reporter with `--verify` in a fresh CPU subprocess, compares all
three local prior exports to the reviewed Git blobs, then validates the complete
matrix, selected map and Williams queue. It imports no prior campaign in its own
interpreter. Incomplete data or mismatched provenance are refused. If no candidate
passes, it leaves the plan unchanged and prints no activation.

After reviewing that output, the same command with `--apply` atomically replaces
only `plan.json`. It starts no GPU work and performs no network, Git commit or
publication actions. The resulting six controller files still need their normal
review, publication and source pin before collection.
