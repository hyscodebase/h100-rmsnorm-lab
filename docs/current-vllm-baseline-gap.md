# Current vLLM baseline gap

## What the existing speedup establishes

The archived shuffle report measures the Triton candidate against the released vLLM 0.10.0 CUDA operator on one H100, CUDA 12.8, PyTorch 2.7.1, and Triton 3.3.1. At 1,024 × 4,096 it reports 7.43–7.58% lower operator latency across three timing seeds, with bitwise agreement on the tested outputs. These numbers establish a result for that release, shape, and stack; they do not establish a speedup over current vLLM or upstream novelty. [Archived report](../experiments/rmsnorm-residual/vllm/SHUFFLE_REPORT.md)

## Current upstream implementation

As checked on 2026-11-30 UTC, the latest official vLLM release is [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), commit [`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca). Its [`csrc/layernorm_kernels.cu`](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/layernorm_kernels.cu) still implements fused add+RMSNorm with a per-row block, FP32 square accumulation, and `cub::BlockReduce<float, 1024>`. For aligned BF16 inputs it dispatches width-8 vector operations; its default maximum block size is 1,024 below 256 tokens and 256 at or above 256 tokens. Batch-invariant mode fixes that maximum at 1,024.

The repository candidate in [`shuffle_kernel.py`](../experiments/rmsnorm-residual/vllm/shuffle_kernel.py) explicitly uses butterfly warp shuffles and a fixed eight-warp sum. That exact sequence is not explicit in v0.34.0's kernel source. This does not prove a novel reduction: CUB may itself compile to warp shuffles. A current-release comparison and generated-code inspection are needed before making an upstream-value claim.

## Baseline feasibility and limits

vLLM v0.34.0 pins PyTorch 2.14.0 in its [release requirements](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/cuda.txt), and its published CUDA wheel is cu130. Official PyTorch 2.14.0 wheels are available for [cu126](https://download.pytorch.org/whl/cu126/torch/) and cu130; the official [cu128 index](https://download.pytorch.org/whl/cu128/torch/) has no 2.14.0 wheel. vLLM's [v0.34.0 installation guide](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) directs users to build from source for a different CUDA/PyTorch setup. The tagged build configuration includes H100/SM90 in its CUDA 12 architecture list and adjusts CUDA 13 dependency extras for CUDA 12 builds ([`CMakeLists.txt`](https://github.com/vllm-project/vllm/blob/v0.34.0/CMakeLists.txt), [`setup.py`](https://github.com/vllm-project/vllm/blob/v0.34.0/setup.py)).

Therefore vLLM v0.34.0 source with PyTorch 2.14.0+cu126 and CUDA 12.6 is a plausible current-source baseline on the assigned H100. NVIDIA documents a minimum driver of 525 for CUDA 12.x minor-version compatibility, so driver 550.144.03 meets that floor; NVIDIA also documents feature and PTX limitations for this mode ([compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)). Actual source build and runtime remain **unqualified**. This would be a source build, not the official cu130 release binary. It is also distinct from adapting the current kernel to the existing Torch 2.7.1/cu128 stack: that adaptation would not reproduce v0.34.0 release performance.

## Conditional next step

After the registered native finite study finishes, review its results and separately register the next protocol before any new GPU collection. The proposed follow-up would build an isolated v0.34.0 source baseline with the cu126 stack and evaluate the unchanged current kernel algorithm against the candidate in that same environment. First preserve build configuration, compiler/CUB versions, binary hashes, and generated-code evidence; then require exact agreement for both updated residual and normalized output before collecting fresh timing. Do not compare its speed directly with old-stack results. The target shapes and seed grid remain unregistered here.

A full Qwen3-8B prefill transfer is a separate downstream question. Its official config has width 4,096, BF16, epsilon 1e-6, and 36 layers ([model config](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)); full-engine integration has not been established by the extracted-operator evidence.
