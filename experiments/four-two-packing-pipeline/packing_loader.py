"""Internal dual-loader, pending a separately reviewed sealed runtime caller.

This file has no CLI and imports no Torch/Triton at module scope. It is not a
runtime capability. The future caller must authenticate BOTH qualifications,
their literal source files and the new registered source pin before calling.
Actual PTX/cubin checks after warmup/capture remain mandatory in that caller.
"""
import importlib.util
from pathlib import Path
import sys


def load_pair(root, *, require_capability, assert_supervised_worker,
              assert_retained_lock, expected_source_hashes, sha, two_helper):
    # All three checks precede candidate imports, hence CUDA-capable imports.
    require_capability()
    assert_supervised_worker()
    assert_retained_lock()
    root=Path(root).resolve()
    grouped=root/'experiments/rmsnorm-residual/vllm/grouped_kernel.py'
    four=root/'experiments/current-four-physical-qualification/candidate_kernel.py'
    two=root/'experiments/current-two-physical-qualification/candidate_kernel.py'
    for path in (grouped,four,two):
        relative=path.relative_to(root).as_posix()
        if sha(path.read_bytes())!=expected_source_hashes[relative]:
            raise ValueError('Dual-loader source differs from reviewed pin: '+relative)
    aliases=('grouped_kernel','candidate_kernel')
    if any(name in sys.modules for name in aliases):
        raise ValueError('A candidate alias was loaded before the dual-loader')
    retained={}
    for name,path in (('grouped_kernel',grouped),('candidate_kernel',four)):
        spec=importlib.util.spec_from_file_location(name,path)
        if spec is None or spec.loader is None: raise ValueError('Cannot load pinned four-packing source')
        module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        spec.loader.exec_module(module)
        retained[name]=module
    four_function=retained['candidate_kernel'].fused_four_physical_late_round
    # Keep original function globals/module objects alive. Only remove the exact
    # entries just installed here. Never overwrite an unrelated existing module.
    for name in aliases:
        if sys.modules.get(name) is not retained[name]:
            raise ValueError('Candidate alias changed during pinned four-packing load')
        del sys.modules[name]
    two_function=two_helper.load_candidate(root)
    if Path(sys.modules['candidate_kernel'].__file__).resolve()!=two:
        raise ValueError('Original two-packing loader resolved another module')
    if Path(sys.modules['grouped_kernel'].__file__).resolve()!=grouped:
        raise ValueError('Original two-packing loader resolved another helper')
    return four_function,two_function,retained
