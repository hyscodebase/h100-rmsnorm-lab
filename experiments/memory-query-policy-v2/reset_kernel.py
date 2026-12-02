"""One integer bit-copy kernel per pair. Imported only after runtime admission.

Arguments are per-slot int16 views, never whole-pool indices. PyTorch forms the
64-bit base pointer; the Triton index covers only 8,388,608 elements.
"""
import triton
import triton.language as tl


@triton.jit
def _reset_bits(dst_x, dst_r, src_x, src_r, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < ELEMENTS
    x_bits = tl.load(src_x + index, mask=mask, other=0)
    r_bits = tl.load(src_r + index, mask=mask, other=0)
    tl.store(dst_x + index, x_bits, mask=mask)
    tl.store(dst_r + index, r_bits, mask=mask)


def reset_pair(dst_x_bits, dst_r_bits, src_x_bits, src_r_bits, *, block=1024):
    tensors = (dst_x_bits, dst_r_bits, src_x_bits, src_r_bits)
    if (any(str(t.dtype) != "torch.int16" or not t.is_contiguous() or t.device.type != "cuda" for t in tensors)
            or any(t.numel() != 8388608 for t in tensors)):
        raise ValueError("Reset requires per-slot contiguous CUDA int16 views of the registered tile")
    if any(t.data_ptr() % 16 for t in tensors):
        raise ValueError("Reset bit-copy pointers must be 16-byte aligned")
    if type(block) is not int or block <= 0 or block & (block - 1):
        raise ValueError("Reset block must be a positive power of two")
    return _reset_bits[(triton.cdiv(8388608, block),)](
        dst_x_bits, dst_r_bits, src_x_bits, src_r_bits, 8388608, block, num_warps=8)
