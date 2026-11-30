# Current vLLM source exact-output qualification — registered finite protocol

Registration checkpoint, 2026-11-30 UTC: `plan.json` has `registered=true` for the eight-unit exact-output grid only. [Issue84](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/84), the completed/reviewed native publication and the [actual build/install record](BUILD_SUCCESS.md) are bound separately. The full unmodified extension built and passed CPU source/build consistency; no extension-load, numerical or performance result exists at source-freeze time. No timing harness or serving engine is present. Runtime still requires the external reviewed build manifest, exact source pin, controller bytes and driver checks.

## Sequence and activation requirements

The preceding native-window study completed all16 timings and four qualifications, published immutable data at `f8b9d586509e809d1b8edb82cfdf5ed903b8c481`, and received a final results review. This separately registered qualification still requires its own source freeze and reviewed build manifest. `qualify` and its worker refuse a false registration before opening an extension, importing Torch/Triton, creating a result or querying a device. Ordinary CPU `dryrun`/`check-source`/`check-build` commands stay available while the plan is a draft.

The registration fields bind the separate issue URL, reviewed native publication revision, exact native summary hash and review URL. Review and commit all eight files in `contract.CONTROL_NAMES`, including the shared-lock implementation and local `campaign.py` coordinator. The coordinator controls unit ordering, transport, acceptance and resume, so its bytes must be source-pinned before the first SSH contact as well as checked by the remote frozen gate. Supply a separate source-pin JSON with `study_id`, `qualification_revision`, `upstream_revision`, `build_manifest_sha256`, `extension_sha256`, `source_identity_sha256` and the exact `controller` path-to-SHA256 map. The source revision lives in this external pin to avoid a self-referential plan hash. Every controller byte must match its literal Git blob and the checkout. Native closure evidence must match both its reviewed Git blob and local file. Its registration flag, actual/registered 16 timing and four qualification counts, four complete/registered arm sets, source controller `67a4f8a0fa05a1b6f03451c67e30b89bc9267831`, 20 unit identities and window-only scope are checked with strict types. The external source pin is created only after committing all eight controller files, and is published before the first GPU unit.

The worker has an inner 300-second deadline. The supervisor allows the frozen 30-second cleanup grace, giving a 330-second process-group limit. Supervisor TERM, HUP and INT handlers kill and reap the worker process group, preserve an interrupted/uncertain checkpoint and restore the previous handlers. Startup signals are blocked only across child creation and handle assignment, then restored in the parent and explicitly unblocked by the internal worker. Repeated signals cannot interrupt the cleanup/receipt phase. An outer timeout also kills and reaps the child group. A checkpoint is saved after all CPU gates and before runtime imports, then after environment/dispatcher checks and every fixture pass. Files and their parent directory are fsynced. Interrupted/timeout evidence preserves completed-call counters and marks further execution unconfirmed without inferring zero GPU calls. Worker checkpoints carry `supervisor_closed=false` until the supervisor has reaped the child and durably closed the lifecycle record. A parent SIGKILL cannot write a final receipt, so an abandoned checkpoint remains unconfirmed even if worker output checks had finished. A single successful unit contains 16 completed baseline and 16 completed candidate calls. There are eight registered units. The controller must require the supervised close, distinguish ordinary numerical rejection from runtime/provenance failure and preserve a resumable unit boundary. No queue, remote worker, scheduling or automatic activation is installed here.

## Shared host GPU lock

The standalone supervisor acquires `${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock`, the same nonblocking `flock` file used by native GPU wrappers. It holds that lock until the child has fully exited, including CUDA-context teardown, and rechecks output existence under the lock. It explicitly passes the locked descriptor and its own PID to the worker with `close_fds=True`, `pass_fds`, `CURRENT_VLLM_GPU_LOCK_FD` and `CURRENT_VLLM_SUPERVISOR_PID`. The worker validates the descriptor's owner, regular-file type, device/inode and exclusive lock, then deliberately retains a bare descriptor until OS process teardown. `_worker` is INTERNAL and must be launched by the public `cli.py qualify` supervisor. Missing/inconsistent supervisor PID or inherited descriptor, a different Linux parent command line, and non-Linux runtime are refused. Do not invoke `_worker` manually. A pre-existing output is preserved rather than overwritten.

Before any worker runtime import, Linux `prctl(PR_SET_PDEATHSIG, SIGKILL)` is armed and the actual parent PID is checked both before and after registration. This covers supervisor SIGKILL and the parent-death setup race without relying on a Python handler interrupting a blocked native call. The internal numerical entry also checks that the current PID is the guarded worker and its declared supervisor is still the actual parent. Portable tests mock this Linux API and test the PID-race/failure branches. The later [CPU-only H100 preflight](../../results/current-vllm-qualification/preflight/20261130T194804Z/PRELIGHT.md) passed real Linux parent-SIGKILL and before-arm parent-exit cases, preserving actual wait statuses and private-lock cleanup. This qualifies those OS lifecycle observations only; the source build and GPU runtime remain unqualified. TERM/HUP/INT cleanup is separately exercised with real CPU subprocess groups on the local host.

Do not wrap the default CLI in another independently opened `flock` of the same path. When an existing SSH wrapper already holds descriptor 9, explicitly pass that same descriptor with `CURRENT_VLLM_GPU_LOCK_FD=9 python3 .../cli.py qualify ...` and retain descriptor 9 across exec. A launcher using Python must also include it in `pass_fds`. A descriptor naming another file or a competing owner is refused without waiting. Neither nested locks on different open-file descriptions nor an unverified environment claim can begin GPU work. CPU planning/source/build checks do not acquire the GPU lock.

## Exact source and build lane

The upstream commit is `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (v0.34.0). Its kernel blob is `8d6741ddac48371391826b20c88465f307fb7fa3`. Only the unmodified official `_C_stable_libtorch` extension is accepted. A source-extracted shim or adapted kernel is outside this plan. `check-source` checks all tracked release files, file modes and symlink text against their literal Git objects. It accepts either a clean checkout or the complete exact default `tools/use_existing_torch.py` transformation of the original requirements and `pyproject.toml`. The helper itself is pinned to blob `ad9878035d5291509dfe5ea1db9e7f18890c67c5`. Exact helper bytes run only on a temporary copy of original dependency files, and working bytes must match every resulting file. Partial transformations, `--prefix` variants that produce different bytes, arbitrary dependency edits, unrelated tracked edits, staged changes and nonignored untracked files are rejected. Ignored in-tree build outputs and out-of-tree build artifacts are accounted for; extra source files elsewhere are rejected. The exact worktree diff hash and helper mode remain in source identity and must match the preserved build artifact.

The unchanged candidate is `shuffle_kernel.fused_shuffle`, including its imported `grouped_kernel.py`, pinned to literal Git bytes at `86988d5a23eba930d29f92610b1b46c10fff9508`. The historical fixture origins (`check.py` and `vllm/run.py`) are pinned separately at that revision. Their old extension loader, timing path and tolerance gates are not imported. `fixtures.py` carries the eight recipes with explicit Torch arguments and no top-level Torch import.

Require exact Torch `2.14.0+cu126` and `torch.version.cuda == "12.6"`, with CUDA Toolkit/NVCC **12.9** and the CUDA 12.9.1 redistribution's CCCL/CUB headers, GCC/G++ 13 or newer, SM90 architecture `9.0`, and non-batch-invariant mode. Pin actual Python and Triton versions in the reviewed manifest. Require exactly one `NVIDIA H100 80GB HBM3`, UUID, total memory, compute capability 9.0 and driver `550.144.03` matching the manifest. This is a custom mixed-minor source-build lane: compiler/toolkit 12.9 with the unchanged Torch cu126 runtime build. It is distinct from the official v0.34.0 cu130 wheel and archived Torch 2.7.1/cu128 results. Successful compilation, extension loading, driver compatibility and numerical qualification remain unqualified.

The [pre-GPU CUDA 12.9 amendment](AMENDMENT_20261201_CUDA129.md) records the failed CUDA 12.6 compilation (425.022 seconds after a 154.667-second successful configure), the three current-source TopK overloads missing from older CCCL headers, and the official CUDA 12.9.1 component provenance. This amendment changes the required compiler/header lane before any GPU qualification result. It does not change Torch, upstream/candidate source pins, numerical fixtures, output gates or registration; `registered=false` remains enforced. Earlier build receipts and their executed builder copies remain historical evidence.

The evidence sought here is C-operator compatibility. The pinned release defaults to native IR with active Inductor compilation and to vllm_c before native without code generation; their BF16 residual-rounding boundaries differ. Those source-defined routes and numerical contracts need separate runtime-configured comparisons before any claim about the current compiled engine. [Pinned CUDA priority source](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/cuda.py#L753-L775)

## Source-derived runtime entry point

Official `csrc/torch_bindings.cpp` at the pinned commit defines namespace `_C`, schema `fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, float epsilon) -> ()`, a CUDA implementation and `REGISTER_EXTENSION(_C_stable_libtorch)`. The unexecuted implementation therefore uses `torch.ops.load_library(extension_path)` and `torch.ops._C.fused_add_rms_norm(x, residual, weight, 1e-6)`. Its internal function requires the in-process sealed capability created by the successful CPU frozen gate and a retained host lock before runtime imports. A caller-supplied dictionary containing a revision is not validation proof. It rejects a pre-existing operator, mismatched argument names/types/mutation aliases/return schema, or an absent CUDA dispatcher kernel. Whether this exact built extension loads with its dependencies remains unqualified. A failure is retained and rejected rather than replaced by a shim.

The expected aligned BF16 dispatch for these row counts is width eight and block size 256. A reviewed dispatch artifact must be supplied before GPU use. The numerical script verifies CUDA registration and aligned contiguous buffers; it does not dynamically measure the block size or prove an internal reduction implementation from Python. Build logs, resolved per-file flags and binary inspection carry that separate evidence. No implicit claim of verified binary dispatch is created by a self-described manifest.

## Proposed finite numerical grid

Rows are 256, 512, 1,024 and 2,048, width 4,096, BF16 and epsilon 1e-6. Fresh proposed seeds are 6500 and 6501. Every row/seed unit runs `random`, `zero_rows`, `cancellation`, `tiny`, `bf16_ties`, `bf16_denominator_tie`, `weight_rounding` and `signed_zero`. Each fixture gets two passes on separately cloned baseline/candidate buffers. The first pass collects actual compiled candidate PTX/cubin and available SASS/TTGIR; the second rechecks both outputs against the same extension after binding those binaries. PTX/cubin and launch/resource identity must stay stable within a unit. Optional SASS availability errors remain per-pass observations and their volatile text does not determine compiled identity.

Require zero BF16 bit mismatches for both updated residual and normalized output. Preserve mismatch counts and first differing coordinates/bits for both outputs in every pass. Preserve source/output hashes, actual buffer pointers, immutable weights, disjoint/aligned input-residual-weight storage, unchanged pointer/shape/dtype/stride contracts, baseline/candidate call counts and actual compiled artifact hashes. In-place means caller-provided input/residual addresses are retained. It does not require values to change for zero/cancellation fixtures.

An ordinary output mismatch marks the numerical gate failed and continues through every remaining fixture/pass in that unit. It never enables timing. Runtime errors, illegal memory access, aliases, weight mutation, source/build identity failure or invalid dispatch registration abort immediately and preserve available evidence. All fixtures are required here; an incompatibility cannot be silently skipped. A reviewed protocol amendment would be needed to change the fixture grid.

`qualified` exits zero, `numerical_rejection` exits two, and runtime/provenance refusal exits one. The latter two states produce no performance claim. No speedup against current vLLM, cross-stack speed ratio, upstream novelty or full Qwen3-8B engine integration is inferred.

## CPU commands available now

```bash
python3 experiments/current-vllm-qualification/cli.py dryrun
python3 experiments/current-vllm-qualification/cli.py check-source --upstream-source /existing/pinned/vllm-checkout
python3 experiments/current-vllm-qualification/cli.py check-build --upstream-source /existing/pinned/vllm-checkout --extension /existing/build/_C_stable_libtorch.abi3.so --build-manifest /existing/build/build-manifest.json
python3 experiments/current-vllm-qualification/test_contract.py
# Optional source/helper tests using an already-local checkout and private copies only
CURRENT_VLLM_UPSTREAM_TEST_ROOT=/existing/pinned/vllm-checkout python3 experiments/current-vllm-qualification/test_contract.py
```

`dryrun` needs only stdlib and local Git. Source/build checks never load the extension or import Torch/Triton. They certify consistency of supplied local bytes and declarations, not a successful source build or runtime qualification. The test's fabricated ELF/manifest artifacts are CPU-only fixtures and are never loaded.

The guarded later command shape is `cli.py qualify --upstream-source ... --extension ... --build-manifest ... --source-pin ... --rows 256 --seed 6500 --output ...`. It is enabled only when every registered CPU/source/build/driver gate succeeds. Preserve the complete build artifacts described below and review their contents before considering activation.

## Build-manifest v1 contract

The runtime record additionally preserves `/proc/self/maps` native-library paths after the environment query, after extension loading and after all fixture passes. Resolved paths, file sizes and device/inode metadata are recorded; mapped CUDA runtime, CUDA driver and libstdc++ files also receive SHA-256 hashes. These are actual loader observations in the custom mixed-minor lane, separate from the CPU-only `ldd` prediction.

The unchanged build ELF has a toolkit `lib/stubs` RPATH search entry; this is preserved and disclosed rather than patched. Before any numerical fixture, after both the device query and extension load, the worker requires exactly one mapped `libcuda.so*` backing file matching the manifest's actual host-driver resolved path, size and SHA-256, with matching maps/stat file identity. Any actually mapped `/stubs/` path, unavailable maps for this check, or driver mismatch aborts the unit as a runtime/provenance rejection. Other metadata collection failures remain explicit unavailable observations. Runtime `LD_LIBRARY_PATH` remains the primary environment's `lib` only.

The following is a schema description, not a completed build manifest. Placeholder strings or hashes must be replaced by actual preserved artifacts and reviewed before freeze.

```json
{
  "schema_version": 1,
  "build_kind": "unmodified_vllm_extension",
  "upstream": {"revision": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca", "target": "_C_stable_libtorch"},
  "source_identity_sha256": "SHA256 of canonical check-source source_identity object",
  "extension": {"path": "_C_stable_libtorch.abi3.so", "sha256": "actual binary SHA256"},
  "software": {"torch": "2.14.0+cu126", "torch_cuda": "12.6", "python": "actual exact version", "triton": "actual exact version"},
  "toolchain": {"nvcc_release": "12.9", "gcc_major": 13, "cuda_archs": ["9.0"], "batch_invariant": false, "nvcc_version": "actual", "cxx_version": "actual", "cmake_version": "actual", "ninja_version": "actual", "cub_version": "actual"},
  "gpu": {"name": "NVIDIA H100 80GB HBM3", "uuid": "actual GPU UUID", "driver": "550.144.03", "device_count": 1, "compute_capability": [9, 0], "total_memory_bytes": 0},
  "dispatch_expectation": {"vector_width": 8, "block_size": 256, "aligned_bf16": true, "proof_required_before_gpu": true},
  "artifacts": {
    "inventory": {"path": "inventory.json", "sha256": "actual SHA256"},
    "configure_log": {"path": "configure.log", "sha256": "actual SHA256"},
    "build_log": {"path": "build.log", "sha256": "actual SHA256"},
    "nvcc_flags": {"path": "per-file-nvcc-flags.txt", "sha256": "actual SHA256"},
    "linkage": {"path": "ldd.txt", "sha256": "actual SHA256"},
    "elf": {"path": "cuobjdump-elf.txt", "sha256": "actual SHA256"},
    "dispatch_review": {"path": "dispatch-review.txt", "sha256": "actual SHA256"},
    "helper_diff": {"path": "helper.diff", "sha256": "actual SHA256"},
    "requirements_snapshot": {"path": "build-requirements.txt", "sha256": "actual SHA256"},
    "fetchcontent": {"path": "dependency-revisions.txt", "sha256": "actual SHA256"}
  },
  "ptx_unavailable_reason": "actual reason if no baseline PTX artifact is supplied",
  "sass_unavailable_reason": "actual reason if no baseline SASS artifact is supplied"
}
```

Artifact paths resolve relative to the manifest directory and every file must match its hash. Optional `artifacts.ptx` and `artifacts.sass` use the same path/hash shape; otherwise preserve an explicit unavailable reason. A legitimately empty helper diff is accepted, and its hash must equal the exact upstream worktree diff hash in source identity. Preserve the helper command separately. The manifest and build proofs remain reviewed engineering evidence, not a mathematical proof of binary provenance. Review records must identify automated model review separately from any actual human review.

See the tracked [build qualification design](../../docs/current-vllm-build-qualification.md) and [targeted source-build commands](../../docs/current-vllm-build-commands.md). The source entry point is defined in [official pinned bindings](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/torch_bindings.cpp).


## Linux lifecycle OS check before activation

After the native 16/4 dataset has closed and been reviewed, run the auxiliary CPU-only Linux check below. It refuses macOS before process tests and validates the supplied native closure. Its CPU supervisor carries an explicit `cli.py qualify` argv marker solely to exercise the unchanged real `/proc` parent check; it never runs live qualification. The artifact records actual SIGKILL/wait statuses, the pre-arm PPID-race refusal, private-lock release, source hashes and cleanup. Review `status=passed` before later activation; this establishes OS lifecycle behavior only, leaving source build, operator runtime and GPU qualification unqualified. No mandatory build-manifest field is added here.

```bash
python3 experiments/current-vllm-qualification/linux_lifecycle_smoke.py --native-summary /path/to/accepted-native-summary.json --output /path/to/new-linux-lifecycle.json
```

## Preparation issue and observed toolchain checkpoint

[Issue #84](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/84) and [draft PR #85](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/85) track engineering preparation. Their creation does not activate the plan. The [environment preparation record](ENVIRONMENT_PREPARATION.md) preserves three failed solves, two successful split-prefix plans and the completed isolated compiler/toolchain installation. That historical note preceded actual Torch installation and source-build completion. The [build-success checkpoint](BUILD_SUCCESS.md) and final manifest now record those engineering observations. Extension loading and numerical qualification remain unobserved at this registration checkpoint.
