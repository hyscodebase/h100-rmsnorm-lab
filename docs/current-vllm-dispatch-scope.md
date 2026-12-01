# Current vLLM dispatch scope

**Source snapshot:** `vllm-project/vllm` commit [`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca), audited from the pinned local clone. The routing findings below are static source analysis; they do not establish a selected default engine route.

**Subsequent direct-operator evidence:** the unmodified current C extension was built and directly invoked on the H100. The [original candidate qualification](../results/current-vllm-qualification/REPORT.md) found normalized-output mismatches; the separate [final-rounding ablation](../results/current-vllm-rounding-ablation/REPORT.md) then qualified both outputs in all 16 registered units. A separately registered [reset-plus-normalization pipeline study](../results/current-c-buffer-pipeline/REPORT.md) is collecting current-C comparisons. These direct `_C::fused_add_rms_norm` observations do not trace IR selection or qualify a full compiled serving engine.

## Routing inference

With batch-invariant mode disabled, `RMSNorm.forward_cuda()` in this snapshot calls `forward_native()` (layernorm.py:101–120); residual mode calls the IR op (79–99). The vLLM C implementation is a separately registered IR implementation: `vllm_c.py:54–87` routes eligible fused-add calls to `torch.ops._C.fused_add_rms_norm` (no variance-size override and compatible weight dtype, lines 47–58).

The CUDA platform’s **default** IR priority is `native` when the compilation backend is Inductor and compilation mode is not `NONE`; otherwise it is `vllm_c`, then `native` (`cuda.py:753–775`). When `VLLM_USE_OINK_OPS` is enabled, Oink is prepended for RMSNorm ops. The Oink implementation is registered only when device capability is at least 100 and an external `torch.ops.oink` namespace/op is available (`oink_ops.py:18–25, 76–87, 90–127`). These are source-derived defaults and gates, not evidence of the active configuration in a particular run; explicit IR-priority configuration, plugin availability, argument support, and compilation settings can change the selected route.

Therefore, qualification of the current `_C.fused_add_rms_norm` operator remains useful evidence for its compatibility/eager lane, but it does not by itself establish performance or correctness of the strongest configured default compiled engine. That claim needs a separate comparison using the actual selected engine and its recorded configuration.

## Numerical contract boundary

The native IR fused op adds `x` and residual in FP32, retains that FP32 sum for variance, and separately casts the returned residual to the input dtype (`ir/ops/layernorm.py:43–62`). The current C++ CUDA fused kernel rounds the sum to the tensor scalar type before variance: the FP16/BF16 vector path adds into `_f16Vec` then computes sum-of-squares from that typed value (`csrc/layernorm_kernels.cu:102–149`; `csrc/type_convert.cuh:104–133, 178–190`); the generic path similarly adds into `scalar_t` before converting to float for variance (`layernorm_kernels.cu:176–206`). The dispatcher may choose vector width 8 or generic width 0 based on alignment, shape, and batch-invariant mode (`layernorm_kernels.cu:337–372`). This source-level ordering means bitwise equivalence to the FP32 native sum is not established; it does not imply every input produces a differing result. Keep the existing C-operator qualification tied to its tested contract and report current-engine compatibility separately.

## Pinned files

Git blob IDs (all from the commit above), with one-based source anchors:

| File | Blob | Relevant lines |
|---|---|---|
| [`layernorm.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/layernorm.py#L79-L120) | `9789dc1751246b06874f0c3243b97453d3569243` | 79–120 |
| [`cuda.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/platforms/cuda.py#L753-L775) | `a3ef3deed34d4dbbf4f59d45e85fc5def74109c2` | 753–775 |
| [`vllm_c.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/kernels/vllm_c.py#L47-L87) | `9bb6943a2cbcfb6f01076a0d2b12a46bba508387` | 47–87 |
| [`oink_ops.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/kernels/oink_ops.py#L18-L127) | `9c1e906a93db16418dc100e54a82cb362504a8b9` | 18–25, 61–127 |
| [`layernorm.py` IR](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/ir/ops/layernorm.py#L43-L62) | `05bfca73bde075ef9dca0ca9033b402be4977710` | 43–62 |
| [`layernorm_kernels.cu`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/layernorm_kernels.cu#L102-L206) | `8d6741ddac48371391826b20c88465f307fb7fa3` | 102–206, 337–372 |
| [`type_convert.cuh`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/type_convert.cuh#L104-L190) | `8093c4bc87115c1a2231bafdfcab1b05fa9f4609` | 104–133, 178–190 |
