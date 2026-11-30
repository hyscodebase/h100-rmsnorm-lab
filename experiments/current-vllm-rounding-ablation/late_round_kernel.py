"""Shuffle-reduction BF16 RMSNorm with a single final normalization cast.

This is an isolated arithmetic ablation. It reuses the historical update and
reduction helpers and changes only the normalization rounding boundary.
"""

import triton
import triton.language as tl

from grouped_kernel import _group_square_sum, _updated
from shuffle_kernel import _ordered_block_sum


@triton.jit
def _late_normalize(X, W, addresses, columns, z, scale):
    weight = tl.load(W + columns).to(tl.float32)
    result = z * scale
    result = result * weight
    tl.store(X + addresses, result.to(tl.bfloat16, fp_downcast_rounding="rtne"))


@triton.jit
def late_round(X, R, W):
    row_offset = tl.program_id(0) * 4096
    thread = tl.arange(0, 256)
    columns = thread[:, None] * 8 + tl.arange(0, 8)[None, :]
    z0 = _updated(X, R, row_offset + columns)
    z1 = _updated(X, R, row_offset + 2048 + columns)
    local_sum = _group_square_sum(z0) + _group_square_sum(z1)
    variance = _ordered_block_sum(local_sum, thread)
    scale = tl.rsqrt(variance / 4096.0 + 1e-6)[:, None]
    _late_normalize(X, W, row_offset + columns, columns, z0, scale)
    _late_normalize(X, W, row_offset + 2048 + columns, 2048 + columns, z1, scale)


def fused_late_round(x, residual, weight):
    return late_round[(x.shape[0],)](x, residual, weight, num_warps=8, enable_fp_fusion=False)
