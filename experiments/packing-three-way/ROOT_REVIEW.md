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

The current PR still leaves registration false; the passing evidence check did
not generate a source pin or enable execution. The H100 host's repository
checkout must be advanced from its stale source revision before registration
and remote source-byte checks can pass. The H100 runtime has not yet admitted a
pilot, and no graph capture, numerical equality, headroom, telemetry coverage,
or performance conclusion is established by this review.

The CUDA graph API does not expose opaque kernel argument pointers through the
used inspection surface. The run records tensor addresses passed at capture,
graph topology metadata, source hashes, replay results, and full-output checks;
the paper must not describe this as direct kernel-parameter introspection.
