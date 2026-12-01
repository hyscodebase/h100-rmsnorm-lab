"""Synthetic CPU ABI/buffer/timeout tests; never construct a real NVML client."""
import base64
import copy
import ctypes as C
import hashlib
import json
import subprocess
import unittest
from unittest import mock
import nvml_process as p
import nvml_observer as o

class NativeInventoryCPU(unittest.TestCase):
    def test_c_verified_layout_and_real_ctypes_callback_capture(self):
        self.assertEqual(p.require_abi(),p.LAYOUT)
        prototype=C.CFUNCTYPE(C.c_int,C.c_void_p,C.POINTER(C.c_uint),C.POINTER(p.ProcessInfo))
        def callback(handle,count,infos):
            self.assertEqual(count[0],64);count[0]=1;infos[0].pid=123;infos[0].usedGpuMemory=24*(1<<30);infos[0].gpuInstanceId=0xffffffff;infos[0].computeInstanceId=0xffffffff;return 0
        f=prototype(callback)
        client=mock.Mock(handle=C.c_void_p(9));client.function.return_value=f
        call=p.capture_list(client,p.FUNCTIONS[0]);self.assertEqual(call['returned_count'],1)
        value=p.synthetic_inventory([]);value['calls'][0]=call
        # Call clocks must be sequential in this fixture too.
        for i in (1,2):value['calls'][i].update(start_ns=call['end_ns']+i*10,end_ns=call['end_ns']+i*10+5)
        self.assertEqual(p.decode_inventory(value),[dict(pid=123,type='C',process_name='',used_gpu_memory_bytes=24*(1<<30))])
        client.function.assert_called_once_with(p.FUNCTIONS[0],C.c_void_p,C.POINTER(C.c_uint),C.POINTER(p.ProcessInfo))

    def test_native_errors_capacity_and_tamper_never_become_empty(self):
        for change in [lambda v:v['calls'][0].update(status=7),lambda v:v['calls'][0].update(status=3),lambda v:v['calls'][0].update(returned_count=65),lambda v:v['calls'][0].update(returned_count=True),lambda v:v['calls'][0].update(buffer_sha256='0'*64),lambda v:v.update(identity={}),lambda v:v['calls'].pop()]:
            value=p.synthetic_inventory([]);change(value)
            with self.assertRaises(ValueError):p.decode_inventory(value)

    def test_graphics_mps_unknown_memory_and_duplicate_pid_refuse(self):
        row=dict(pid=42,used_gpu_memory_bytes=24*(1<<30))
        for index in (1,2):
            value=p.synthetic_inventory([row]);value['calls'][index].update({k:v for k,v in value['calls'][0].items() if k not in ['function','start_ns','end_ns']})
            with self.assertRaisesRegex(ValueError,'Graphics or MPS'):p.decode_inventory(value)
        for rows in [[dict(pid=0,used_gpu_memory_bytes=1)],[dict(pid=42,used_gpu_memory_bytes=(1<<64)-1)],[row,row]]:
            with self.assertRaises(ValueError):p.decode_inventory(p.synthetic_inventory(rows))

    def test_sampler_timeout_preserves_partial_bytes_without_retry(self):
        observer=o.Observer(p.IDENTITY['gpu_uuid'],p.IDENTITY['driver'])
        error=subprocess.TimeoutExpired(['CPU_SYNTHETIC'],5,output=b'partial stdout',stderr=b'partial stderr')
        with mock.patch.object(subprocess,'run',side_effect=error) as run:
            result=observer.sample()
        self.assertEqual(run.call_count,1);self.assertEqual(result['status'],'unavailable')
        self.assertEqual(base64.b64decode(result['sampler_transport']['partial_stdout_base64']),b'partial stdout')
        self.assertEqual(base64.b64decode(result['sampler_transport']['partial_stderr_base64']),b'partial stderr')

    def test_unavailable_sampler_keeps_native_buffers_and_return_code(self):
        value=dict(status='unavailable',resource={'memory_used_bytes':99},native_inventory=p.synthetic_inventory([]),error={'message':'CPU synthetic failure'})
        q=subprocess.CompletedProcess([],1,json.dumps(value).encode(),b'CPU stderr')
        with mock.patch.object(subprocess,'run',return_value=q):result=o.Observer(p.IDENTITY['gpu_uuid'],p.IDENTITY['driver']).sample()
        self.assertEqual(result['native_inventory'],value['native_inventory']);self.assertEqual(result['resource'],value['resource']);self.assertEqual(result['sampler_transport']['returncode'],1);self.assertEqual(result['status'],'unavailable')

if __name__=='__main__':unittest.main()
