"""CPU capability/context-failure fixtures; no real Torch/CUDA execution."""
import sys
import types
import unittest
from unittest import mock

import protocol
import runtime


class RuntimeGuardsCPU(unittest.TestCase):
    def test_narrow_native_scope_refuses_before_worker_lock_or_gpu_imports(self):
        plan={'CPU_ONLY_SYNTHETIC':True}
        # Deliberately fabricated internal token to exercise scope separation,
        # never a source/native qualification or a production admission path.
        token=protocol.PreparedPipeline(plan_sha256=protocol.sha(protocol.canonical(plan)),
            eligibility_sha256='a'*64,pipeline_pin_sha256='b'*64,ablation_pin_sha256='c'*64,
            manifest_sha256='d'*64,extension_sha256='e'*64,source_identity={},manifest={},prior_controller={},
            timing_pin_sha256=None,capability_scope='sampler_native',_seal=protocol._SEAL)
        with mock.patch.object(runtime.gpu_lock,'assert_supervised_worker') as worker, \
             mock.patch.object(runtime.gpu_lock,'assert_retained_for_runtime') as lock:
            with self.assertRaisesRegex(ValueError,'cannot enter CUDA runtime'):
                runtime.run_prepared(plan,token,None,{}, {},lambda:None)
            worker.assert_not_called();lock.assert_not_called()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_eight_warps_alone_cannot_admit_a_changed_reset_binary(self):
        metadata=dict(num_warps=8,n_regs=18,n_spills=0,artifact_sha256=dict(ptx='0'*64,cubin='1'*64))
        with mock.patch.object(runtime,'_codegen',return_value=(metadata,{})):
            with self.assertRaisesRegex(RuntimeError,'Original reset compiled identity'):runtime._save_codegen(None,None,'reset',{})

    def test_ready_sampler_is_closed_if_cuda_context_entry_fails(self):
        class Context:
            def __enter__(self):raise RuntimeError('CPU-only context entry failure')
            def __exit__(self,*unused):return False
        torch=types.SimpleNamespace(cuda=types.SimpleNamespace(Event=mock.Mock(),stream=lambda stream:Context()))
        stream=types.SimpleNamespace(synchronize=mock.Mock())
        sampler=types.SimpleNamespace(start=mock.Mock(),close=mock.Mock())
        with self.assertRaisesRegex(RuntimeError,'CPU-only context'):
            runtime._measure(torch,None,stream,1,sampler_factory=lambda:sampler)
        sampler.start.assert_called_once();sampler.close.assert_called_once()


if __name__ == '__main__':unittest.main()
