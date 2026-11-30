# Unmodified current-vLLM target: successful build/install checkpoint

The sixth build attempt successfully configured, compiled and installed the unmodified vLLM v0.34.0 `_C_stable_libtorch` target. This is an **engineering build/install result**. At this pre-execution checkpoint, the finite qualification is registered separately; the current-source extension has no numerical GPU qualification or performance result. Earlier device/context metadata queries are separate observations, not operator qualification. Evidence export attempt4 completed, and actual CPU `check-build` passed. The final manifest binds the original build ELF, RPATH supplement and host-driver file. No extension-load success, dynamic launch observation or numerical result is claimed by this engineering checkpoint.

The upstream revision remains `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; historical candidate/fixture sources and numerical criteria remain unchanged. The actual source checkout used for this build is `/tmp/h100-vllm034-cu126/src/vllm`, with build directory `/tmp/h100-vllm034-cu126/build-attempt6`. Installation uses the separate task-local primary environment under `/root/Data/h100-vllm034-cu126/env`.

## Successful attempt 6

Each preserved phase receipt records `status=success`, return code zero, no timeout and no resource abort. Durations are host engineering wall times, not GPU kernel measurements.

| Phase | UTC start → finish on 2026-11-30 | Elapsed seconds | Receipt |
|---|---|---:|---|
| CMake configure | 21:16:14.366782 → 21:19:08.475879 | 174.109 | [configure.json](../../results/current-vllm-qualification/build/attempt6/configure.json) |
| Previously failing cooperative TopK object probe | 21:19:08.610104 → 21:20:10.770124 | 62.160 | [topk-probe.json](../../results/current-vllm-qualification/build/attempt6/topk-probe.json) |
| Complete `_C_stable_libtorch` target build | 21:20:12.528588 → 21:34:53.081716 | 880.553 | [build.json](../../results/current-vllm-qualification/build/attempt6/build.json) |
| Official CMake component install | 21:37:36.500630 → 21:37:41.930292 | 5.430 | [install.json](../../results/current-vllm-qualification/build/attempt6/install.json) |

The build-tree ELF is `/tmp/h100-vllm034-cu126/build-attempt6/_C_stable_libtorch.abi3.so`, **437,395,744 bytes**, SHA256:

```text
86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a
```

The install receipt confirms that this build-tree ELF remained unchanged after installation. This hash identifies that build-tree object; it is not an unverified assertion that every installed/exported copy has identical bytes or loading behavior. The selected eventual loading artifact, its actual path, RPATH/linkage and hash still need the final export/review. Relocating identical bytes can change `$ORIGIN` resolution.

## Compiler/header amendment and earlier failures

The successful configuration is a custom mixed-minor source build: **NVCC 12.9.86, CCCL/CUB 2.8.2 (`CUB_VERSION=200802`), GCC/G++ 13.4, and unchanged Torch `2.14.0+cu126` / `torch.version.cuda="12.6"`**. The assigned driver remains `550.144.03`. Build success establishes that this toolchain compiled this target; it does not establish driver/runtime compatibility or reproduce the official vLLM cu130 wheel. See the [pre-GPU amendment and primary API evidence](AMENDMENT_20261201_CUDA129.md) and [official redistribution/layout receipts](../../results/current-vllm-qualification/cuda129-bootstrap/SCOPE.md).

The chronological negative results remain part of the record:

| Earlier phase | Observed failure and boundary |
|---|---|
| Attempts 1–2, CUDA 12.6 configuration | Toolkit include-layout discovery failed; these were not completed target builds. [Attempt 1](../../results/current-vllm-qualification/build/attempt1/INTERPRETATION.md) · [Attempt 2](../../results/current-vllm-qualification/build/attempt2/INTERPRETATION.md) |
| Attempt 3, minimal CUDA 12.6 components | Configuration passed in 147.791 s; compilation failed in 10.440 s on missing cuBLAS development headers. [Record](../../results/current-vllm-qualification/build/attempt3/INTERPRETATION.md) |
| Attempt 4, complete CUDA 12.6 payload | Configuration passed in 154.667 s; compilation failed in 425.022 s on missing current-source TopK `cuda::ptx` overloads. The receipt records no resource abort. This is a header/API availability failure, not an OOM or RMSNorm numerical mismatch. [Record](../../results/current-vllm-qualification/build/attempt4/INTERPRETATION.md) |
| Attempt 5, first CUDA 12.9 layout | Compiler-ID linking failed in 7.626 s because official payload libraries were in `lib` while the unchanged NVCC profile expected `lib64`. A separately receipted task-local relative alias corrected the layout. [Record](../../results/current-vllm-qualification/build/attempt5/INTERPRETATION.md) |

No vLLM operator source or vendor compiler/header bytes were patched to force success. The subsequent successful TopK object and complete target build follow the documented compiler/header change. Older dated status notes showing a build in progress remain historical checkpoints rather than replacement results.

## Actual source checkout after build/install

The post-build source check passed all **9,108 tracked files** at the same actual root-owned local-disk checkout, retaining the clean upstream identity. Its observed canonical full source-identity SHA256 is:

```text
311aa016f50696aa68a55f66bc5995007109607776cf7b25dd4a585c4d5315da
```

Before the strict source audit, 33 legitimate ignored generated files were hash-inventoried, archived and moved to recoverable quarantine. The archive is **24,887 bytes**, SHA256 `e874eff032bfa68b5508d4d01393beb30ab97b40d3c022ac92159ea771bdf43a`. Its locally preserved tar contains 33 regular members; the source record reports an empty tracked diff afterward. This preserves generated build evidence without substituting a different pristine checkout. [Recovery record](../../results/current-vllm-qualification/build/attempt6-generated-source/record.json) · [Generated-source archive](../../results/current-vllm-qualification/build/attempt6-generated-source/generated-source.tar.gz)

## Export and qualification boundary

Evidence-export attempts are separate from build attempts. Exporter 1 encountered a wrapper mismatch; exporter 2 used the wrong build metadata key; exporter 3 was interrupted during redundant PTX extraction. Preserve those failed/interrupted attempts and their logs independently. Exporter 4 is in progress at this checkpoint and must not be represented as already successful or silently substituted for the earlier history.

The coordinator's subsequent CPU verification reported **61 tests passing in 12.352 seconds**. These cover CPU software checks; they are not numerical GPU evidence. A final exporter bundle, reviewed manifest and dispatch evidence, registered qualification issue, eight-file source freeze and external source pin remain separate requirements before the public supervised GPU path. No registration or source pin is created by this note. No current-source speedup, serving-engine integration or isolated operator correctness claim follows from the successful compilation/install.

Final pre-execution manifest SHA-256: `b4410fc6934ad9f08e7b98137ecf39d2825fb358c66f7a6a09f022b3a6ed144b`. Its selected ELF is the unchanged original build artifact, copied to the canonical Data path. Prefixed readelf confirms the build RPATH includes `lib/stubs`; CPU ldd resolves the real system driver. The registered worker therefore checks actual mapped host-driver path, file size/SHA and maps/stat identity before any fixture, and rejects an actually mapped stub. Full-module PTX extraction succeeded but contains no exact RMSNorm entry, consistent with the RMSNorm command targeting `sm_90` SASS only; exact-symbol SASS is retained. Large text proofs are gzip-compressed losslessly for Git delivery; full ELF binaries remain on the H100 with their hashes published.
