"""Paired vLLM 0.34.0 C-provider dispatch for residual BF16 RMSNorm."""

from collections import Counter
from pathlib import Path
import sys

import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "rmsnorm-residual" / "vllm"))
sys.path.insert(0, str(EXPERIMENTS / "current-vllm-rounding-ablation"))
from fixtures import make_inputs
from late_round_kernel import fused_late_round


class Dispatch:
    def __init__(self, original, arm, batch, target):
        self.original = original
        self.arm = arm
        self.batch = batch
        self.target = target
        self.audit_capture = False
        self.audit_outputs = False
        self.audit_calls = True
        self.capture_stock_rows = Counter()
        self.capture_candidate_rows = Counter()
        self.reset()

    def reset(self):
        self.stock_calls = 0
        self.eligible_stock_calls = 0
        self.candidate_calls = 0
        self.shadow_mismatches = []

    def eligible(self, x, residual, weight, epsilon, variance_size):
        if (
            variance_size is not None
            or epsilon != 1e-6
            or x.ndim != 2
            or x.shape[1] != 4096
            or not 256 <= x.shape[0] <= 2048
            or x.shape != residual.shape
            or weight is None
            or weight.shape != (4096,)
            or not x.is_cuda
            or x.device != residual.device
            or x.device != weight.device
            or x.dtype != torch.bfloat16
            or residual.dtype != x.dtype
            or weight.dtype != x.dtype
        ):
            return False
        if self.target == "decode" and x.shape[0] != self.batch:
            return False
        if self.target == "prefill" and x.shape[0] == self.batch:
            return False
        tensors = (x, residual, weight)
        return (
            all(tensor.is_contiguous() and tensor.data_ptr() % 16 == 0 for tensor in tensors)
            and len({tensor.untyped_storage().data_ptr() for tensor in tensors}) == 3
        )

    def prewarm(self):
        """Compile the candidate before entering CUDA Graph capture."""
        if self.arm != "candidate":
            return
        x = torch.zeros((max(self.batch, 256), 4096), device="cuda", dtype=torch.bfloat16)
        residual = torch.zeros_like(x)
        weight = torch.ones(4096, device=x.device, dtype=x.dtype)
        fused_late_round(x, residual, weight)
        torch.cuda.synchronize()

    def qualify(self, seed=0):
        """Compare both in-place outputs on inputs independent of model timing."""
        device = torch.device("cuda")
        generator = torch.Generator(device=device).manual_seed(seed)
        fixture_rows = next(rows for rows in (256, 512, 1024, 2048) if rows >= self.batch)
        fixtures = {}
        for fixture in (
            "random", "zero_rows", "cancellation", "tiny", "bf16_ties",
            "bf16_denominator_tie", "weight_rounding", "signed_zero",
        ):
            x, residual, weight = make_inputs(torch, fixture, fixture_rows, generator, device)
            x = x[:self.batch].clone()
            residual = residual[:self.batch].clone()
            stock_x, stock_residual = self.original(x.clone(), residual.clone(), weight, 1e-6)
            fused_late_round(x, residual, weight)
            fixtures[fixture] = {
                "activation": int((x.view(torch.int16) != stock_x.view(torch.int16)).count_nonzero().item()),
                "residual": int((residual.view(torch.int16) != stock_residual.view(torch.int16)).count_nonzero().item()),
            }
        return {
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
        if candidate:
            if self.audit_calls:
                self.candidate_calls += 1
            if self.audit_outputs:
                control_x, control_residual = x.clone(), x_residual.clone()
                expected_x, expected_residual = self.original(
                    control_x, control_residual, weight, epsilon, variance_size
                )
                fused_late_round(x, x_residual, weight)
                self.shadow_mismatches.append(
                    (
                        (x.view(torch.int16) != expected_x.view(torch.int16)).count_nonzero(),
                        (x_residual.view(torch.int16) != expected_residual.view(torch.int16)).count_nonzero(),
                    )
                )
            else:
                fused_late_round(x, x_residual, weight)
            return x, x_residual
        if self.audit_calls:
            self.stock_calls += 1
            if eligible:
                self.eligible_stock_calls += 1
        return self.original(x, x_residual, weight, epsilon, variance_size)

    def telemetry(self):
        mismatches = {"activation": 0, "residual": 0}
        if self.shadow_mismatches:
            activation, residual = zip(*self.shadow_mismatches)
            mismatches["activation"] = int(torch.stack(activation).sum().item())
            mismatches["residual"] = int(torch.stack(residual).sum().item())
        return {
            "provider": "vllm_c",
            "stock_calls": self.stock_calls,
            "eligible_stock_calls": self.eligible_stock_calls,
            "candidate_calls": self.candidate_calls,
            "capture_stock_rows": dict(self.capture_stock_rows),
            "capture_candidate_rows": dict(self.capture_candidate_rows),
            "shadow_checked_calls": len(self.shadow_mismatches),
            "shadow_mismatches": mismatches,
        }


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
    dispatcher = Dispatch(provider.impl_fn, arm, batch, target)

    # vLLM hashes provider source with inspect.getfile(impl_fn).
    def dispatch(x, x_residual, weight, epsilon, variance_size=None):
        return dispatcher(x, x_residual, weight, epsilon, variance_size)

    dispatch._rmsnorm_lab_dispatch = True
    provider.impl_fn = dispatch
    return dispatcher
