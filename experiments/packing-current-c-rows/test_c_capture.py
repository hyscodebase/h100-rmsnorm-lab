"""Fake-graph CPP-void/Triton-codegen boundary checks; not GPU evidence."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import runtime as r
class Graph:
    def __init__(self,**kwargs):pass
    def raw_cuda_graph(self):return 42
    def instantiate(self):pass
    def replay(self):pass

def kernel(warps):
    return SimpleNamespace(metadata=SimpleNamespace(num_warps=warps),n_regs=18 if warps==8 else 56,n_spills=0,asm={'ptx':'CPU_ONLY_SYNTHETIC_'+str(warps),'cubin':b'CPU_ONLY_SYNTHETIC_'+str(warps).encode()})

class CaptureRoles(unittest.TestCase):
    def capture(self,backend,norm):
        fake=SimpleNamespace(cuda=SimpleNamespace(CUDAGraph=Graph,graph=lambda *a,**k:nullcontext(),stream=lambda *a:nullcontext()))
        stream=SimpleNamespace(synchronize=lambda:None);reset=SimpleNamespace(reset_pair=Mock(return_value=kernel(8)))
        metadata,_=r._codegen(kernel(4));identity=dict(num_warps=4,n_regs=56,n_spills=0,artifact_sha256={k:metadata['artifact_sha256'][k] for k in ('ptx','cubin')})
        state={'row_views':{512:{backend:[(object(),object())]}},'row_bit_views':{512:{backend:[(object(),object())]}},'src_x_bits':[0]*2048,'src_r_bits':[0]*2048,'weight':object(),'expected_candidate_codegen':identity}
        record={};q=SimpleNamespace(codegen=Mock(side_effect=AssertionError('Reset must not use candidate-only qualification gate')))
        with patch.object(r.graph_metadata,'graph_metadata',return_value={'status':'CPU_ONLY_SYNTHETIC'}):
            r._capture(fake,q,reset,norm,state,1,backend,512,stream,record,{},lambda:None)
        return record,reset
    def test_cpp_none_return_has_only_reset_jit_artifact(self):
        norm=Mock(return_value=None);record,reset=self.capture('A',norm)
        self.assertEqual(norm.call_count,1152);self.assertEqual(reset.reset_pair.call_count,1152)
        self.assertEqual(set(record['compiled_codegen']),{'reset_m512'})
    def test_four_candidate_return_has_original_candidate_identity(self):
        norm=Mock(return_value=kernel(4));record,_=self.capture('B',norm)
        self.assertEqual(norm.call_count,1152);self.assertEqual(set(record['compiled_codegen']),{'reset_m512','candidate'})
        self.assertEqual(record['compiled_codegen']['candidate']['num_warps'],4)
    def test_swapped_or_missing_timed_role_fails_before_graph_inspection(self):
        for backend,value in [('A',kernel(4)),('B',None)]:
            with self.subTest(backend=backend),self.assertRaises(RuntimeError):self.capture(backend,Mock(return_value=value))
if __name__=='__main__':unittest.main()
