# Pre-GPU toolchain amendment: CUDA 12.9 compiler, unchanged Torch cu126

The plan remains **unregistered (`registered=false`)**. This is an engineering correction made before any current-source GPU qualification result, source pin or performance collection. It changes `environment.cuda_toolkit_release` from `12.6` to `12.9`, the matching hard-pinned semantic constant, the expected NVCC probe and the illustrative reviewed-manifest/compiler-prefix fields. Torch stays exactly `2.14.0+cu126` and `torch.version.cuda` stays `12.6`.

## Observed failure and source reason

The full CUDA 12.6 payload allowed the fourth source build to configure successfully in **154.667 seconds**. Compilation of the unmodified `_C_stable_libtorch` target then failed after **425.022 seconds** at current-source TopK calls. These are engineering build durations, not GPU kernel timings. The failed build does not establish that the RMSNorm operator is incorrect or that a modified source substitute is acceptable. Preserve the original build receipt, logs and executed builder bytes as the CUDA 12.6 negative result.

The pinned upstream [`cooperative_topk.cuh`, lines 128–140](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/cooperative_topk.cuh#L128-L140) requires these overloads:

| Current-source call | Official CCCL 2.8.0 definition |
|---|---|
| `mbarrier_try_wait_parity(sem_relaxed, scope_cta, barrier, parity)` | [generated mbarrier_try_wait_parity.h](https://github.com/NVIDIA/cccl/blob/v2.8.0/libcudacxx/include/cuda/__ptx/instructions/generated/mbarrier_try_wait_parity.h) |
| `mbarrier_arrive_expect_tx(sem_relaxed, scope_cta, space_shared, barrier, count)` | [generated mbarrier_arrive_expect_tx.h](https://github.com/NVIDIA/cccl/blob/v2.8.0/libcudacxx/include/cuda/__ptx/instructions/generated/mbarrier_arrive_expect_tx.h) |
| `cp_async_bulk(space_shared, space_global, destination, source, bytes, barrier)` | [generated cp_async_bulk.h](https://github.com/NVIDIA/cccl/blob/v2.8.0/libcudacxx/include/cuda/__ptx/instructions/generated/cp_async_bulk.h) |

The source/API audit found that CCCL 2.7.0 lacks these required overloads; its older [mbarrier wait](https://github.com/NVIDIA/cccl/blob/v2.7.0/libcudacxx/include/cuda/__ptx/instructions/mbarrier_wait.h), [mbarrier arrive](https://github.com/NVIDIA/cccl/blob/v2.7.0/libcudacxx/include/cuda/__ptx/instructions/mbarrier_arrive.h) and [bulk copy](https://github.com/NVIDIA/cccl/blob/v2.7.0/libcudacxx/include/cuda/__ptx/instructions/cp_async_bulk.h) headers are the comparison. The [official CCCL version mapping](https://github.com/NVIDIA/cccl/blob/v2.8.0/README.md) associates CCCL 2.7 with CUDA 12.8 and CCCL 2.8 with CUDA 12.9. Thus a CUDA 12.8 header upgrade alone does not resolve this exact source requirement. The newer overloads are guarded by `__cccl_ptx_isa >= 860`; the [CUDA 12.8 PTX reference](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html) documents PTX ISA 8.6, while the [12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) give the earlier toolkit context. Compiler ISA support and the presence of the required C++ overloads are separate requirements.

## Exact official component lane

Use the [NVIDIA CUDA 12.9.1 redistribution manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json), whose release label is `12.9.1` and release date is `2025-06-05`. The preparation audit compared the downloaded CCCL archive with its publisher SHA256 and read its CUB version as `200802`. The finite official-component assembly is separate from installing or changing the host NVIDIA driver.

| Manifest component | Version | Publisher archive SHA256 |
|---|---|---|
| `cuda_nvcc` Linux x86_64 | `12.9.86` | `7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35` |
| `cuda_cccl` Linux x86_64 | `12.9.27` | `8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa` |

The planned separate compiler prefix is `/root/Data/h100-vllm034-cu126/cuda129-official-payload`; `/root/Data/h100-vllm034-cu126/env/bin/python` and the Data base name remain unchanged because the Torch wheel is still cu126. The example configuration names this prefix but retains `reviewed=false` and other placeholders. `LD_LIBRARY_PATH` remains **primary/lib only**, so CUDA stubs or blanket CUDA-prefix libraries do not override Torch's pip NVIDIA dependencies. No legacy `rmsnorm.setup` activation is used.

## Scope and acceptance after the amendment

This is a **custom mixed-minor source-build configuration**, with NVCC/CCCL from CUDA 12.9 and Torch built for CUDA 12.6. It is neither the official vLLM cu130 wheel nor a claim of tested CUDA 12.9 runtime compatibility. GCC/G++ 13, SM90 `9.0`, the single H100 identity and driver `550.144.03` remain required. NVIDIA's [minor-version compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) gives the CUDA 12.x Linux floor as 525.60.13 and describes feature/PTX limitations; satisfying a version floor is not proof that this extension will load or run. Prior Torch-cu126 device queries are not CUDA-12.9-built extension qualification.

All source pins remain unchanged: upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, required unmodified `_C_stable_libtorch`, candidate and historical fixture revision `86988d5a23eba930d29f92610b1b46c10fff9508`. The eight fixtures, rows 256/512/1024/2048, width 4096, seeds 6500/6501, BF16 epsilon 1e-6, two passes, exact two-output bit comparison, pointer/weight gates, shared lock and finite unit lifecycle remain unchanged. The proposed grid still contains **128 matched comparisons and 128 calls per implementation** (256 combined calls), with no timing collection.

The new toolkit must still finish its bounded assembly, preserve actual compiler/header identities, compile the unmodified target and pass the reviewed manifest/source/build gates. Extension loading, actual CUDA dispatch, driver behavior and exact output qualification remain unqualified. Separate protocol freeze, reviewed source pin and explicit registration are still required before any GPU unit. No source pin or activation is created by this amendment.
