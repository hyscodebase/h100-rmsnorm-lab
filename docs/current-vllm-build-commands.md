# vLLM v0.34.0 targeted source-build route

Historical CUDA 12.6 design reference. Actual execution is recorded in the [preparation status](../results/current-vllm-qualification/STATUS.md). The untouched release target failed in a separate TopK operator with the complete CUDA 12.6 headers; the [pre-GPU amendment](../experiments/current-vllm-qualification/AMENDMENT_20261201_CUDA129.md) now selects CUDA 12.9 compiler/CCCL with the same Torch 2.14.0+cu126 wheel. The full original C extension has since built successfully under that amended lane and has been directly invoked on the H100; the original candidate failed exactness and a separately registered final-rounding candidate passed 16 units. [Qualification](../results/current-vllm-qualification/REPORT.md) · [Rounding ablation](../results/current-vllm-rounding-ablation/REPORT.md). The commands below retain the earlier proposal chronologically; its unknowns refer to that stage. These operator results do not qualify a full serving engine.

## Cheapest unmodified vLLM operator route

The tagged [`CMakeLists.txt`](https://github.com/vllm-project/vllm/blob/v0.34.0/CMakeLists.txt) itself documents direct CMake building/installing one extension target. It defines CUDA target `_C_stable_libtorch` around the full stable operator source list, including unchanged `csrc/layernorm_kernels.cu` and its official bindings. This avoids building/installing every Python/Rust extension through `setup.py` or starting the serving engine. It is **not** a single-kernel-only build: the target compiles the broad stable LibTorch extension and configuration may populate FetchContent dependencies (notably CUTLASS 4.7.1). It is the least-broad official CMake target located; success, build size, and duration on this host are unverified.

After a post-campaign resource gate, use a fresh disposable checkout at the exact commit and isolated Python 3.11–3.14 environment. Install official PyTorch 2.14.0 CUDA 12.6 from the [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/), then use the tagged [existing-Torch procedure](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/):

```bash
git checkout 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
python tools/use_existing_torch.py
uv pip install -r requirements/build/cuda.txt
```

The helper edits requirements and `pyproject.toml` to remove Torch constraints. Run it only in the disposable checkout; capture its diff. The CUDA build requirements pin `torch==2.14.0`, so verify the helper removed those entries and verify `python -c 'import torch; print(torch.__version__, torch.version.cuda)'` reports the intended `2.14.0+cu126` environment before configuring.

The tagged CMake file documents direct component builds (`cmake --build . --target NAME`, then `cmake --install . --component NAME`). For the stable LibTorch target, the source-derived command template is:

```bash
mkdir -p build
cd build
TORCH_CUDA_ARCH_LIST=9.0 cmake -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DVLLM_PYTHON_EXECUTABLE="$(command -v python)" \
  -DCMAKE_INSTALL_PREFIX="$PWD/.." \
  -DNVCC_THREADS=1 ..
cmake --build . --target _C_stable_libtorch --parallel 2
cmake --install . --component _C_stable_libtorch
```

`TORCH_CUDA_ARCH_LIST=9.0` is a proposed H100-only input, not an observed resolved build setting. vLLM normalizes architecture targets per source; its docs say global `+PTX` requests are ignored for general targets. Therefore retain `9.0` without `+PTX`, and require configure/build logs to confirm the selected architecture and actual per-file NVCC flags before accepting the build. The tagged GPU installation guide requests GCC/G++ 13 or later, although the [top-level CMake guard](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/CMakeLists.txt#L23-L29) only rejects versions below 11.3. Prefer the guide's compiler lane and record actual build success rather than treating either check as compatibility proof. CUDA 12.6 NVCC is the proposed compiler for this lane; driver 550.144.03 compatibility and runtime still need empirical qualification.

## Finite preflight and stop rules

After the campaign gate, capture once: source hash/status; Python and `uv`; installed Torch version/CUDA; `cmake`, Ninja, GCC/G++, and `nvcc` versions; toolkit root; `df -h` on the chosen build volume; available memory; and GPU/driver identity. Use CUDA 12.6 already on the host or provision it into an isolated toolkit prefix within the existing authorized environment-setup scope. Set finite build time, disk and parallelism limits from that inventory before starting; two compile jobs and one NVCC thread are conservative template values, not upstream estimates or a registered choice. Preserve the resolved limits and actual resource use with the build log. Stop on resource pressure, driver/runtime error, source mutation outside the helper's documented dependency edits, or architecture mismatch; preserve logs and do not patch kernel code to force completion.

## Required qualification artifacts

Keep the untouched kernel and binding hashes, full helper diff, exact source commit/clean state, PyTorch wheel identity, build requirements snapshot, compiler/tool versions, environment variables, CMake configure and build logs, resolved `CUDA_ARCHS` and per-file flags, FetchContent dependency revisions, extension path/hash, and `cuobjdump` ELF/PTX/SASS plus `ldd` output. To test the registered operator without loading a model or engine, first establish an isolated `torch.ops.load_library` invocation for the installed extension; whether package registration/import dependencies permit that remains unresolved. If it requires editing the operator or substituting a wrapper, classify the result as a source-extracted proxy, not the untouched vLLM extension.

No timing follows automatically. Only after this build and exact two-output bitwise/alias qualification pass should a separate reviewed and registered protocol compare the unchanged candidate and upstream operator in this same environment. Do not reuse the old-stack speed ratio or preregister a target/seed grid here.

Primary source references: [v0.34.0 CMake source and direct-target instructions](https://github.com/vllm-project/vllm/blob/v0.34.0/CMakeLists.txt), [v0.34.0 CUDA build requirements](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/build/cuda.txt), [v0.34.0 existing-Torch helper](https://github.com/vllm-project/vllm/blob/v0.34.0/tools/use_existing_torch.py), [v0.34.0 build guide](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/), [PyTorch 2.14.0 cu126 command](https://pytorch.org/get-started/previous-versions/).
