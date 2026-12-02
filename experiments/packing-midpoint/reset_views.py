"""Internal draft adapter for prefix resets; no public GPU capability or CLI.

The future sealed caller must authenticate this adapter and the original reset
source before importing CUDA-capable code. The full-size path delegates to the
unchanged historical wrapper; the prefix path calls its exact JIT body with a
new, explicitly checked per-slot size. Actual GPU proof remains required.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=ROOT/'experiments/four-two-packing-pipeline/reset_kernel.py'
ORIGINAL_SHA='299310539631ced2e2ade24be92fc3bc5d89d6a779237a8e3d892ff1698cc084'


def checked_rows(tensors):
    if len(tensors)!=4:raise ValueError('Four per-slot bit views required')
    rows=tensors[0].shape[0]
    if type(rows) is not int or rows not in (1024,2048):raise ValueError('Unregistered row size')
    for t in tensors:
        if (tuple(t.shape)!=(rows,4096) or str(t.dtype)!='torch.int16' or t.device.type!='cuda'
                or not t.is_contiguous() or tuple(t.stride())!=(4096,1) or t.numel()!=rows*4096
                or t.data_ptr()%16):
            raise ValueError('Reset requires a contiguous aligned CUDA per-slot prefix')
    return rows


class ResetAdapter:
    def __init__(self,original):self.original=original
    def reset_pair(self,dx,dr,sx,sr):
        rows=checked_rows((dx,dr,sx,sr))
        if rows==2048:return self.original.reset_pair(dx,dr,sx,sr)
        elements=rows*4096
        return self.original._reset_bits[((elements+1023)//1024,)](dx,dr,sx,sr,elements,1024,num_warps=8)


def load_prepared(*,require_capability,assert_supervised_worker,assert_retained_lock):
    require_capability();assert_supervised_worker();assert_retained_lock()
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()!=ORIGINAL_SHA:
        raise ValueError('Historical reset source differs')
    if 'reset_kernel' in sys.modules:raise ValueError('Reset alias already loaded before sealed admission')
    spec=importlib.util.spec_from_file_location('reset_kernel',ORIGINAL)
    module=importlib.util.module_from_spec(spec);sys.modules['reset_kernel']=module;spec.loader.exec_module(module)
    return ResetAdapter(module)
