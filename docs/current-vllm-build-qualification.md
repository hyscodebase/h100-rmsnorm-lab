# vLLM v0.34.0 source-baseline build qualification

Historical staged design, written before environment setup. The native study has since closed and been reviewed in PR #83. The original source plan was subsequently registered, the full C extension built, and eight direct-operator units completed; the old candidate failed normalized-output exactness. A separate final-rounding candidate then passed 16 units. [Build evidence](../results/current-vllm-qualification/STATUS.md) · [Original qualification](../results/current-vllm-qualification/REPORT.md) · [Rounding ablation](../results/current-vllm-rounding-ablation/REPORT.md). Full-engine routing and performance remain outside these results. The original CUDA 12.6 build failed in another operator and the [pre-GPU amendment](../experiments/current-vllm-qualification/AMENDMENT_20261201_CUDA129.md) selects CUDA 12.9 compiler/CCCL while retaining Torch 2.14.0+cu126. Original design steps below are retained as chronology, not a claim that no setup occurred.

## Objective and fixed source identity

The intended evidence is operator-level compatibility with the current C++ implementation. The [source routing audit](current-vllm-dispatch-scope.md) shows that active Inductor and no-codegen defaults can choose different IR implementations and numerical contracts. A successful C-operator build or bitwise gate would not establish current compiled-engine performance or end-to-end model compatibility.

Qualify a reproducible operator-level baseline from the unmodified vLLM v0.34.0 source, then qualify the existing Triton candidate in the same software environment. Keep this separate from the archived vLLM 0.10.0/Torch 2.7.1/cu128 comparison. The target is source commit [`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`](https://github.com/vllm-project/vllm/releases/tag/v0.34.0); the kernel source is [`csrc/layernorm_kernels.cu`](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/layernorm_kernels.cu), fetched blob SHA `8d6741ddac48371391826b20c88465f307fb7fa3` in the source audit. Preserve that file byte-for-byte. It implements the current CUB `BlockReduce` fused add+RMSNorm path, not the candidate's hand-written shuffle implementation.

## Initial software lane, superseded before GPU data

Use an isolated environment and exact pins:

- vLLM source tag/commit above, clean checkout.
- PyTorch `2.14.0+cu126`; vLLM v0.34.0 requires PyTorch 2.14.0. PyTorch's official 2.14.0 installation matrix offers CUDA 12.6, CUDA 13.0, and CUDA 13.2; it does not list cu128. [PyTorch 2.14.0 install matrix](https://pytorch.org/get-started/previous-versions/)
- CUDA Toolkit/compiler 12.6.x, targeting H100 `sm_90` explicitly. PyTorch release material lists CUDA 12.6.3 support for Hopper. vLLM v0.34.0's CMake architecture logic includes SM90 below CUDA 12.8. [PyTorch release matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) · [vLLM v0.34.0 CMake](https://github.com/vllm-project/vllm/blob/v0.34.0/CMakeLists.txt)
- Host driver remains 550.144.03. NVIDIA's documented CUDA 12.x minor-compatibility floor is driver 525. This meets the stated floor, with limited-feature and PTX caveats; source build/runtime support on this actual host remains to be qualified. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

Do not call this the official vLLM binary: the [v0.34.0 release manifest](https://github.com/vllm-project/vllm/releases/tag/v0.34.0#install) identifies CUDA 13.0 release binaries. Its exact release notes/assets take precedence over the installation guide's inconsistent generic CUDA 12.9 wording. This lane is a v0.34.0 **source build** on PyTorch/CUDA 12.6. Do not substitute Torch 2.7.1/cu128 or silently adapt the v0.34 kernel to that older stack.

## Staged decision path

### 0. Wait and gate

Wait for the current native finite study to finish. Review its terminal state and preserve its registered artifacts before any setup. Keep all qualification work isolated from its source tree, Python environment, CPU load, and GPU process. This document registers no shapes, seeds, timing count, or acceptance threshold.

### 1. Prefer the unmodified release extension

In a fresh environment, install the pinned official PyTorch cu126 wheel and matching build prerequisites from the v0.34.0 tag. The tagged [vLLM installation guide](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) gives this existing-PyTorch source route: install Torch first, then in a disposable checkout run `python tools/use_existing_torch.py`, `uv pip install -r requirements/build/cuda.txt`, and `uv pip install --no-build-isolation -e .`. Use a separate copy of the exact v0.34.0 checkout because the helper may adjust dependency requirements; record the resulting diff and verify that `csrc/layernorm_kernels.cu` and its required headers remain byte-identical to the tagged blobs. Build the tagged CUDA extension from that source. Do not load a model or start a serving engine. The objective is only to expose and call the registered `fused_add_rms_norm` operator. The v0.34.0 source-build guide requires GCC/G++ >=13; record the actual compiler.

Qualification artifacts must identify the exact source commit and clean status, kernel/header file hashes, build command and full log, Python/compiler/CMake/NVCC versions, Torch version and `torch.version.cuda`, Triton version, driver/GPU identity after the study, selected CUDA architecture, linked extension hash, and extracted PTX/SASS where available. Confirm the actual dispatch is width 8 and block size 256 for the tested aligned BF16 row shapes in non-batch-invariant mode; record any fallback. Preserve a binary-level explanation of the selected CUB reduction and compiler output. If dependencies, the compiler, driver behavior, or feature use prevent a clean build/run, stop and retain the failure log rather than editing kernel arithmetic to force success.

### 2. Only if the official extension build is impractical

An isolated harness may compile the **unchanged** v0.34.0 `layernorm_kernels.cu` and required vLLM headers, with a local binding/launch shim. This is not a standalone translation unit: the kernel uses `torch::stable` tensor interfaces and vLLM helper/dispatch headers, while [`torch_bindings.cpp`](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/torch_bindings.cpp) registers the operator through `STABLE_TORCH_LIBRARY`; the tagged CMake groups it into `_C_stable_libtorch`. An extracted harness therefore needs explicit stable-ABI registration and build/wrapper work. It is a source-extracted operator proxy, not an unmodified vLLM extension and not stock vLLM performance. Hash and publish the shim/build files, state every wrapper/dispatch difference, and confirm they preserve the v0.34.0 kernel template, CUB call, width, block size, stream, and in-place contract. If any change touches the reduction, arithmetic, vectorization, or launch configuration, it is no longer a qualified current-source baseline; stop or label it as an adaptation.

### 3. Exact-output qualification before timing

Before the first GPU qualification, freeze and register a separate qualification protocol containing the exact source/build identity, fixture shapes, seeds and output gates; this design document alone is not that registration. Run the baseline and candidate sequentially on identical cloned input buffers; verify the designated input and residual buffers are mutated in place and no accidental aliasing or stale state leaks between calls. For each deterministic fixture, compare **both** the updated residual and normalized output bit-for-bit. Include ordinary seeded BF16 data, rounding-boundary cases, signed zero, and the existing repository fixtures where compatible. Record mismatch counts and first differing coordinates. Require zero bit mismatches before any timing design is proposed. A numerical failure ends this path; do not relax to tolerance for an exactness claim.

Compile the unchanged candidate source under the same PyTorch/cu126 environment. Record actual Triton and compiler versions, candidate PTX/SASS and binary/cache hashes, launch metadata, and build provenance. Re-run numerical checks after capturing final binaries so evidence identifies the exact artifacts later considered for timing.

## Gate to a later performance study

Only after source/build provenance, dispatch verification, and two-output bitwise qualification pass should a separate timing protocol be drafted and registered. It must use the current-source baseline and candidate in this same environment, matched inputs and buffer restoration, randomized paired order, and fresh seeds. Keep that future target/seed grid and performance threshold explicitly unregistered until a protocol review. Report any result as a source-built vLLM v0.34.0/cu126 comparison, never as a v0.34.0 cu130 wheel measurement or a cross-stack speed ratio.

Full Qwen3-8B prefill/engine transfer is a later, separate downstream study. Model configuration matches width 4,096, BF16, epsilon 1e-6, and 36 layers, but full-engine integration is not established by the extracted operator. [Official model config](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)
