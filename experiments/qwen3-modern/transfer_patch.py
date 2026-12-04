"""Epsilon-specific counterpart to the qualified Qwen3 late-rounding candidate."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import triton
import triton.language as tl

base_spec = spec_from_file_location("qwen3_modern_patch_base", Path(__file__).with_name("modern_patch.py"))
base = module_from_spec(base_spec)
base_spec.loader.exec_module(base)

from grouped_kernel import _group_square_sum, _updated
from late_round_kernel import _late_normalize
from shuffle_kernel import _ordered_block_sum


EPSILON = 1e-5
VARIANT = "late-round-bf16-width4096-eps1e-5"


@triton.jit
def late_round_transfer(X, R, W, EPS: tl.constexpr):
    row_offset = tl.program_id(0) * 4096
    thread = tl.arange(0, 256)
    columns = thread[:, None] * 8 + tl.arange(0, 8)[None, :]
    z0 = _updated(X, R, row_offset + columns)
    z1 = _updated(X, R, row_offset + 2048 + columns)
    local_sum = _group_square_sum(z0) + _group_square_sum(z1)
    variance = _ordered_block_sum(local_sum, thread)
    scale = tl.rsqrt(variance / 4096.0 + EPS)[:, None]
    _late_normalize(X, W, row_offset + columns, columns, z0, scale)
    _late_normalize(X, W, row_offset + 2048 + columns, 2048 + columns, z1, scale)


def fused_transfer(x, residual, weight):
    return late_round_transfer[(x.shape[0],)](
        x, residual, weight, EPSILON, num_warps=8, enable_fp_fusion=False
    )


class TransferDispatch(base.Dispatch):
    def eligible(self, x, residual, weight, epsilon, variance_size):
        # The base guard encodes Qwen3's epsilon. Check the real transfer
        # epsilon before reusing the rest of its shape and buffer contract.
        return epsilon == EPSILON and super().eligible(x, residual, weight, 1e-6, variance_size)

    def prewarm(self):
        if self.arm != "candidate":
            return
        x = torch.zeros((self.batch, 4096), device="cuda", dtype=torch.bfloat16)
        fused_transfer(x, torch.zeros_like(x), torch.ones(4096, device=x.device, dtype=x.dtype))
        torch.cuda.synchronize()

    def qualify(self, seed=0):
        device = torch.device("cuda")
        generator = torch.Generator(device=device).manual_seed(seed)
        fixture_rows = next(rows for rows in (256, 512, 1024, 2048) if rows >= self.batch)
        fixtures = {}
        for fixture in (
            "random", "zero_rows", "cancellation", "tiny", "bf16_ties",
            "bf16_denominator_tie", "weight_rounding", "signed_zero",
        ):
            x, residual, weight = base.make_inputs(torch, fixture, fixture_rows, generator, device)
            x = x[:self.batch].clone()
            residual = residual[:self.batch].clone()
            stock_x, stock_residual = self.original(x.clone(), residual.clone(), weight, EPSILON)
            fused_transfer(x, residual, weight)
            fixtures[fixture] = {
                "activation": int(_bit_mismatches(x, stock_x).item()),
                "residual": int(_bit_mismatches(residual, stock_residual).item()),
            }
        return {
            "epsilon": EPSILON,
            "variant": VARIANT,
            "rows": self.batch,
            "seed": seed,
            "fixtures": fixtures,
            "passed": not any(count for fixture in fixtures.values() for count in fixture.values()),
        }

    def __call__(self, x, x_residual, weight, epsilon, variance_size=None):
        eligible = self.eligible(x, x_residual, weight, epsilon, variance_size)
        candidate = eligible and self.arm == "candidate"
        if self.audit_capture and eligible and torch.cuda.is_current_stream_capturing():
            counts = self.capture_candidate_rows if candidate else self.capture_stock_rows
            counts[x.shape[0]] += 1
        if not candidate:
            if self.audit_calls:
                self.stock_calls += 1
                if eligible:
                    self.eligible_stock_calls += 1
            return self.original(x, x_residual, weight, epsilon, variance_size)

        if self.audit_calls:
            self.candidate_calls += 1
        if self.audit_outputs:
            stock_x, stock_residual = self.original(
                x.clone(), x_residual.clone(), weight, epsilon, variance_size
            )
            fused_transfer(x, x_residual, weight)
            self.shadow_mismatches.append(
                (_bit_mismatches(x, stock_x), _bit_mismatches(x_residual, stock_residual))
            )
        else:
            fused_transfer(x, x_residual, weight)
        return x, x_residual

    def telemetry(self):
        return {**super().telemetry(), "epsilon": EPSILON, "variant": VARIANT}


def _bit_mismatches(actual, expected):
    return (actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero()


def install(arm, batch, target):
    if arm not in ("stock", "candidate") or target not in ("decode", "prefill", "all"):
        raise ValueError("Unsupported normalization arm or scope")
    if not 256 <= batch <= 2048:
        raise ValueError("Registered batch must be in [256, 2048]")

    import vllm
    import vllm.kernels
    from vllm import ir

    if vllm.__version__.split("+", 1)[0] != "0.34.0":
        raise RuntimeError(f"Expected vLLM 0.34.0, found {vllm.__version__}")
    provider = ir.ops.fused_add_rms_norm.impls["vllm_c"]
    if not (provider.inplace and provider.supported):
        raise RuntimeError("Current vLLM C provider is unavailable for this device")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("_C::fused_add_rms_norm", "CUDA"):
        raise RuntimeError("The stock fused RMSNorm CUDA operator is unavailable")
    if getattr(provider.impl_fn, "_rmsnorm_lab_dispatch", False):
        raise RuntimeError("Normalization dispatch already installed in this worker")
    dispatcher = TransferDispatch(provider.impl_fn, arm, batch, target)

    # Keep a function wrapper so vLLM can hash the IR provider's source.
    def dispatch(x, x_residual, weight, epsilon, variance_size=None):
        return dispatcher(x, x_residual, weight, epsilon, variance_size)

    dispatch._rmsnorm_lab_dispatch = True
    provider.impl_fn = dispatch
    return dispatcher
