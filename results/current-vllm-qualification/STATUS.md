# Current-vLLM qualification preparation status

Snapshot: 2026-11-30T20:50:38.213343+00:00. **No current-baseline numerical GPU qualification or performance collection has run.** The plan remains `registered=false`; [Issue84](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/84) and [draftPR85](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/85) track preparation.

| Phase | Observed status | UTC start | UTC finish | Evidence and meaning |
| --- | --- | --- | --- | --- |
| Linux lifecycle + inventory | 0 | captured19:48UTC | see raw capture | [Raw record](preflight/20261130T194804Z/preflight-status.json): CPU-only actual Linux parent-death checks passed; old environment inventory |
| Exact Conda prefixes | 0 | 2026-11-30T20:04:16.548561+00:00 | 2026-11-30T20:05:53.531982+00:00 | [Raw record](toolchain-install/20261130T200416Z/status.json): Installed 52 + 49 package entries; all101 archive SHA256 identities verified |
| Official Torch + build requirements | 0 | 2026-11-30T20:06:21.669515+00:00 | 2026-11-30T20:10:26.444479+00:00 | [Raw record](torch-install/20261130T200621Z/status.json): Torch2.14.0+cu126 / Triton3.8.0; import leftCUDAuninitialized |
| CMake configure attempt1 | failed | 2026-11-30T20:16:12.047670+00:00 | 2026-11-30T20:16:17.875567+00:00 | [Raw record](build/attempt1/configure.json): Failed: legacy CUDA_INCLUDE_DIRS missing at top-level prefix |
| CMake configure attempt2 | failed | 2026-11-30T20:20:26.713834+00:00 | 2026-11-30T20:20:44.969092+00:00 | [Raw record](build/attempt2/configure.json): Failed after actualNVCC12.6/GCC13.4 ABI probe: Torch-vendored toolkit include search |

New observations after the earlier table: the [third configure](build/attempt3/configure.json) succeeded in147.791seconds, then [actual compilation](build/attempt3/build.json) failed in10.440seconds on missing cuBLAS headers. Both exact drivers and all logs are retained. [Device-context metadata](build/device-metadata/device-metadata.json) subsequently confirmed CUDA initialization and the assigned H100 identity, with zero explicit operator calls; this is separate from the earlier CUDA-uninitialized import.

The [official extracted development payloads](full-toolkit-bootstrap/SOURCE.md) now supply a task-local CUDA prefix with complete compiler/math-library headers. No installer or driver payload ran, and recorded global CUDA paths/loaded-driver text stayed unchanged. A fresh fourth build passed configuration in154.667seconds and is compiling the unmodified87-task target; no successful extension or numerical result is claimed until its receipt closes.

Three failed package solves and both successful separate-prefix plans are retained in [bootstrap records](toolchain-bootstrap/20261130T195907Z/). The [environment note](../../experiments/current-vllm-qualification/ENVIRONMENT_PREPARATION.md) explains solver constraints and exact installation identities. [101 actual package archive checks](toolchain-install/20261130T200416Z/package-identity-verification.json) distinguish direct byte hashes from metadata.

All9,108 tracked files of pinned vLLMv0.34.0 and the historical candidate/fixture sources passed CPU source consistency checks. A byte-identical local-disk source copy avoids NFS ownership limitations; the operator sources have not been patched. The second attempt confirms a compiler ABI probe, not a completed extension. Actual build, extension loading, registered exact-output grid and any later timing remain separate gates. Scope is current C-operator compatibility/eager behavior; default compiled/nativeIR and serving behavior are not qualified.

Every capture has its own SHA256SUMS. Public replay code marked unexecuted is separate from the private driver that produced the Linux capture. The frozen native factorial dataset remains at f8b9d586509e809d1b8edb82cfdf5ed903b8c481; these engineering records do not alter it.

## CUDA 12.9 amendment and latest build checkpoint

The [complete CUDA12.6 attempt](build/attempt4/INTERPRETATION.md) failed after425.022seconds at unsupported TopK cuda::ptx overloads; its154.667-second configuration and complete failed compiler logs are preserved. The [first CUDA12.9 compiler-ID check](build/attempt5/INTERPRETATION.md) exposed lib-vs-lib64 layout and failed before any vLLM object or GPU result. [Official redistribution identities and separate alias receipt](cuda129-bootstrap/SCOPE.md) preserve both the new payload and the internal lib64-to-lib layout correction.

The next fresh configuration succeeded in174.109seconds; the previously failing exact TopK object compiled successfully in62.160seconds. The remaining full-target build is in progress (last observed84/86 tasks at2026-11-30 21:30UTC); no linked extension or current-baseline GPU result is yet claimed by this snapshot.

The current plan remains false, binds8 controller files including the coordinator, and keeps all numeric inputs/criteria unchanged. CPU tests cover the exact local-disk upstream exception, process-only Git safe.directory and resume/tamper refusal. The [actual supervisor environment smoke](preflight/runtime-environment-smoke/response.json) confirmed Git access to the NFS lab and root-owned source, GCC13.4 and primary-prefix libstdc++ without importing Torch or invoking GPU operations.
