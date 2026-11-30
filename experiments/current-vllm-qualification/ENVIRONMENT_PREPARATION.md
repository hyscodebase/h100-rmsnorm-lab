# Isolated environment preparation

The latest observed software checkpoint is 2026-11-30 20:10:26 UTC: **both isolated prefixes and official Torch 2.14.0+cu126 / Triton 3.8.0 installed successfully**. Torch import left CUDA uninitialized. The original build requirements supplied the current pip CMake 4.4.5 executable after the earlier Conda CMake 4.5.1 installation. No vLLM extension build, extension load, numerical GPU qualification or performance result is established. The qualification protocol remains disabled. Earlier installation/version checkpoints below are retained with their timestamps.

## Bootstrap and host

The host recorded Ubuntu 22.04.1 LTS and glibc 2.35. The official [micromamba 2.9.0 Linux-64 asset](https://github.com/mamba-org/micromamba-releases/releases/download/2.9.0-0/micromamba-linux-64) passed the bootstrap SHA-256 check and reported version 2.9.0. Its expected digest was `366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3`. [OS](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/os-release.txt) · [glibc](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/glibc.txt) · [Checksum/version output](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/stdout.log) · [Bootstrap command](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/bootstrap.sh)

## Failed solves and the split-prefix choice

Two full `cuda-toolkit=12.6.3` solves failed, using the original channel ordering and then an NVIDIA-first retry. The first diagnostic was terse. The retry exposed `libnpp=12.2.5.30` requiring `cuda-version >=12.4,<12.5.0a0`, which conflicted with the requested CUDA 12.6 closure. The solver also listed a Windows-only alternative requiring `__win`; that alternative is not evidence that the Linux host changed platform. [Original failure](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/solve.json) · [NVIDIA-first diagnostic](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/solve-nvidia-first.json)

A smaller combined compiler/components solve also failed. The selected CUDA NVCC package metadata constrained `gcc_impl_linux-64 >=6,<13`, while the requested host compiler was GCC 13.4.0. This is a recorded package-solver conflict. It does not establish that NVCC can or cannot compile the target with an externally selected GCC 13 host compiler. [Combined diagnostic](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/solve-components.json)

Separate host and CUDA prefixes then resolved successfully with `success=true` and `dry_run=true`:

| Prefix | Resolved packages | Solver FETCH bytes | Selected components |
| --- | ---: | ---: | --- |
| `/root/Data/h100-vllm034-cu126/env` | 52 | 258,086,040 (258.1 MB) | Python 3.12.16, GCC/G++ 13.4.0, CMake 4.5.1, Ninja 1.13.2 |
| `/root/Data/h100-vllm034-cu126/cuda126` | 49 | 273,203,991 (273.2 MB) | CUDA compiler 12.6.3, NVCC 12.6.85 and selected CUDA development components; solver dependency GCC/G++ 12.4.0 |

MB uses decimal bytes. FETCH totals describe those dry-run records and do not measure installed footprint or actual network transfer after cache reuse. These are selected component packages, rather than a successfully solved full `cuda-toolkit` metapackage. [Host dry run](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/solve-host.json) · [CUDA dry run](../../results/current-vllm-qualification/toolchain-bootstrap/20261130T195907Z/solve-cuda-prefix.json)

The local `h100-solve-host.json` and `h100-solve-cuda.json` staging copies are semantically identical to those archived JSON files, despite formatting-dependent byte hashes. The diagnostic staging copies match the archived failure records. Package URLs in the plans identify [conda-forge](https://conda.anaconda.org/conda-forge/) and the [NVIDIA CUDA 12.6.3 channel](https://conda.anaconda.org/nvidia/label/cuda-12.6.3/).

## Confirmed installation and remaining qualification

Installation consumed the exact resolved URL/checksum lists in two isolated prefixes. It started at 20:04:16.548561 UTC and completed at 20:05:53.531982 UTC with exit code zero. Actual version commands reported Python 3.12.16, conda-forge GCC 13.4.0-20, NVCC 12.6.85, CMake 4.5.1 and Ninja 1.13.2. [Installation status](../../results/current-vllm-qualification/toolchain-install/20261130T200416Z/status.json) · [Actual version output](../../results/current-vllm-qualification/toolchain-install/20261130T200416Z/stdout.log)

The 52-package host explicit list has SHA-256 `d5642078ebfef0d1e2bbe3fbf01ed43186f15cafb7ef221dfb37acbf77b92766`; the 49-package CUDA list has SHA-256 `df0bae98204b451476a163f810c4d44a0ae1788539c89474870726307816c8f3`. Each list uses `@EXPLICIT` package URLs with checksum fragments. The saved installation lists match the corresponding staging files byte for byte. [Host list](../../results/current-vllm-qualification/toolchain-install/20261130T200416Z/host-explicit.txt) · [CUDA list](../../results/current-vllm-qualification/toolchain-install/20261130T200416Z/cuda-explicit.txt)

GCC/G++ 12.4.0 in the CUDA prefix satisfies that prefix's solver metadata. It is not the designated compiler for the current vLLM source build. The intended compiler remains GCC/G++ 13.4.0 from the host prefix. Actual NVCC use of that compiler remains **unqualified until CMake configuration and the source build confirm it**. Preserve the resolved `CMAKE_CUDA_HOST_COMPILER`, per-file NVCC commands, SM90 architecture, dependency versions and build logs; do not infer compiler-pair compatibility from two successful installs or `--version` output.

The next software lane remains official [PyTorch 2.14.0+cu126](https://download.pytorch.org/whl/cu126/torch/) followed by the unchanged [vLLM v0.34.0 source target](https://github.com/vllm-project/vllm/blob/v0.34.0/CMakeLists.txt) in this same isolated environment. Torch installation, source-build completion and exact two-output GPU qualification each need their own observed result. This preparation note records no new GPU work and changes no protocol, source pin or goal.

## Subsequent Torch installation checkpoint

The separate install completed at 20:10:26 UTC with exit zero. The observed lane is Torch `2.14.0+cu126`, Triton `3.8.0`, Python `3.12.16`; importing Torch left CUDA uninitialized. The official Torch wheel SHA-256 is `e9922441cb2ed269742a46246840c53634ca963f8b0a38d30182c28b4e8388da`. Installing the original build requirements also supplied a pip CMake `4.4.5` executable, superseding the earlier Conda CMake `4.5.1` command. A missing-NumPy import warning is preserved; no numerical effect has been evaluated. [Torch receipts and package reports](../../results/current-vllm-qualification/torch-install/20261130T200621Z/)

The exact 101 installed Conda package entries match their planned URL/MD5 identities, and all 101 cached archive SHA-256 values and installed metadata match the saved solver SHA-256 identities. The first flat-cache lookup found no archives; the corrected verification used the nested cache paths from installed metadata. The install JSON itself did not expose SHA-256, so it was not treated as an archive hash measurement. [Actual archive verification](../../results/current-vllm-qualification/toolchain-install/20261130T200416Z/package-identity-verification.json) · [Verification boundaries](../../results/current-vllm-qualification/toolchain-install/20261130T200416Z/verification-summary.json)

## Subsequent complete development payload layout

The minimal Conda CUDA prefix passed compiler/toolkit configuration but actual target compilation failed on a missing cuBLAS development header. The failed10.440-second compilation is preserved with its147.791-second successful configure. A fresh build now uses unchanged compiler/development/math-library files extracted from the official NVIDIA CUDA12.6.3 runfile and assembled at a separate task-local prefix. This is a custom payload layout, not a claim that the NVIDIA installer ran. [Input URL, local hash and per-file provenance](../../results/current-vllm-qualification/full-toolkit-bootstrap/SOURCE.md)

The assembly records2,599 component entries at2,563 unique destination paths (2,494 unique regular files, approximately4.99GB), including internal relative symlinks. File collisions had to be identical. No driver/GUI/integration installer was executed, and global CUDA links and loaded driver-version text matched before/after. Earlier Conda/pip records remain unchanged; these new files do not overwrite the old CUDA prefix or Python environment. The new prefix's NVCC is12.6.85. A completed unmodified extension and exact numerical qualification remain required.
