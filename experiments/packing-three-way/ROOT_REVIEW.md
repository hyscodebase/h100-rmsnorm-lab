# Implementing-root source review

Review date: 2026-12-02 (Asia/Seoul)

This is the implementing root's source review, not blinded independent review,
GitHub CI, or H100 evidence. It covers the registered-gate prototype, sealed
preparation path, one-unit public supervisor, resumable coordinator, H100
runtime source, and raw-result reconstruction.

## Review outcome

The execution order keeps the plan and publication checks ahead of CUDA-capable
imports. The worker must inherit the public supervisor's live PID and shared
GPU-lock descriptor. The source pin covers the runtime and coordinator source
bytes. The coordinator accepts only closed successful records, preserves raw
SSH transport and compiled artifacts, and refuses automatic retry after an
ambiguous unit. The fixed output allocation remains 72 GiB and refuses to
shrink if the host lacks the declared reserve.

Both the local coordinator and the remote worker require the registered
source-pin commit to be an ancestor of `origin/main`; a local or unpublished
registration branch cannot submit a GPU unit.

The four/two candidate kernels and shared grouped helper are authenticated at
their exact candidate commits. They are separate from the qualification
controller source maps and are checked directly before the loaders can import
them.

The main-branch registration command can refresh these bindings after a
controller PR lands; it rebuilds source hashes from the current main tree
before writing a new pin.

The measurements compare C++, four-warp Triton, and two-warp Triton using the
same two timed output objects. A separate C++ reference pair supports full-row
checks and prefix-tail validation. The report computes the four/two and
four/C++ decisions independently and keeps the whole-triplet full-memory gate
separate.

## CPU-only evidence from this continuation

- Python syntax compilation succeeded for 17 modified/new source files.
- `cli.py dryrun` returned `registered: false` and `gpu_queried: false`.
- `design.py` reported the frozen 18-unit/108-period grid without GPU work.
- Registration evidence validation passed against `origin/main`: it authenticated
  the current-C summary at publication `2e785a79f2ed131354838d0a4a20355c879f88e7`,
  its historical input blobs, and both published positive qualification packages.
- The parent contains 2,115 retained input files (about 281 MB). The runtime
  admission now reads those immutable objects in one binary-safe `git
  cat-file --batch` call instead of starting one Git process per file; the
  registration evidence check passed with the batched reader.
- After that change, syntax compilation succeeded for the two updated Python
  sources and registration evidence validation passed again.
- After adding the main-publication gate, syntax compilation succeeded for the
  updated preparation and coordinator sources; the design-only CLI still
  reported `registered: false` and `gpu_queried: false`.
- Remote CPU-only admission exposed a mismatch between candidate source blobs
  and qualification controller maps; the runtime now authenticates those
  candidate/helper blobs directly from their fixed candidate commits.
- Public campaign, registration, timing-pin, and publication help commands
  loaded successfully.
- No unit-test suite was run for this continuation. Earlier design and adapter
  test receipts remain tied to their historical source snapshots.

## Limits before results

The registered plan and its source pin are now published on main. The H100 lab
checkout is synchronized to that main revision, and its CPU-only source/build
admission passed. There is no positive pilot result yet, and no graph capture,
numerical equality, memory headroom, telemetry coverage, or performance
conclusion is established.

The first seed-8500 supervisor attempt closed with return code 2 before Torch
or CUDA imports. The helper loader read `root_path` from the public proof
mapping instead of the process-local prepared capability. Its runtime-rejection
record and transport are retained; it contains no compiled artifacts or timing
samples and is not accepted as a pilot. The coordinator now reports a nonzero
remote CLI result explicitly while preserving that attempt and still refusing
automatic retry.

After PR #133 published the refreshed source pin, a source-path review found
two additional dispatch defects before another pilot was submitted: the
qualification loader referenced an undefined `capability` name instead of the
validated `prepared` object, and the runtime requested helper key `two` while
the loader returns `two_physical`. Both paths are corrected in the current
source change. Python syntax compilation and `git diff --check` pass for the
changed runtime files. No unit-test suite or new GPU work was run for this
source correction; a fresh registered source pin is required after it lands.

## H100 pilot attempt after PR #135

The next attempt passed preparation, loaded the H100 runtime and allocated all
four fixed output tensors. The allocator peak reached 77,342,973,952 bytes
(about 72 GiB); after the final treatment allocation it reported 7,031,488,512
free bytes. The first four-physical normalization compilation then stopped at
the runtime codegen metadata check. The candidate launch's cubin/resource
check had passed; the failure came from mismatched internal schemas: prepared
expectations exposed a flat `cubin_sha256`, while runtime compared a nested
`artifact_sha256` map containing PTX and cubin hashes. The preparation identity
now carries that same PTX/cubin map so the full runtime comparison can succeed
when both match the qualified evidence.

The record has zero graph captures, pilot conditions, or timing periods. Its
seven files, including three reset-kernel artifacts, were hash-verified and
archived outside the reusable pilot path at
`/root/Data/h100-vllm034-cu126/qualification/same-output-512-three-backend-20261202/failed-attempts/pilot-s8500-codegen-metadata-shape-20261202`.
The failed attempt is not accepted as a pilot and cannot be resumed under the
changed source pin.

## Positive pilot and timing-pin admission

After the codegen metadata shape was aligned, the seed-8500 pilot closed
qualified with 45/45 samples, 18 graph configurations, and bit-exact output
checks. Its fixed output pools peaked at 77,342,973,952 allocator bytes, with
6,530,269,184 bytes free after graph capture. The full record, supervisor
receipts, 12 compiler artifacts, and H100 telemetry observations were
published in PR #138. The calibration fixes 384 replay bursts per held-out
period; the 39.775-second wall projection applies to one period, not the full
108-period cohort.

The pinned `pin_timing.py` helper rejected the published pilot because it
compared `git branch -r --contains` output lines without stripping their
indentation. The pilot is already on `origin/main`. To preserve the source pin
and pilot identity, `results/packing-three-way/pilot/supervisor/pin_timing_compat.py`
normalizes only those output lines and delegates all validation and derivation
to the unchanged pinned helper. The PR publishes the resulting timing pin
before held-out timing begins.

The CUDA graph API does not expose opaque kernel argument pointers through the
used inspection surface. The run records tensor addresses passed at capture,
graph topology metadata, source hashes, replay results, and full-output checks;
the paper must not describe this as direct kernel-parameter introspection.
