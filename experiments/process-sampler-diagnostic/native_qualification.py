"""Prospective native sampler-only action; source implementation is unqualified."""
import ctypes
import json
import os
from pathlib import Path
import platform
import sys
import time

import gpu_lock
import protocol


def run(plan, prepared, args, record, artifacts, checkpoint):
    identity=protocol.require_prepared(prepared,plan)
    if identity.get('capability_scope')!='sampler_native':
        raise ValueError('Native sampler qualification requires its narrow source capability')
    gpu_lock.assert_supervised_worker();gpu_lock.assert_retained_for_runtime()
    from sampler_session import Session
    from nvml_reader import NvmlReader
    import lifecycle_fixture
    pin_raw=Path(args.pipeline_pin).read_bytes()
    if protocol.sha(pin_raw)!=identity['pipeline_pin_sha256']:
        raise ValueError('Native sampler source pin changed after preparation')
    pin=json.loads(pin_raw)
    directory=Path(args.output).parent/(Path(args.output).stem+'-samplers')
    directory.mkdir(mode=0o700,exist_ok=False)
    record.update(gpu_work_started=False,requested_gpu_uuid=plan['registration']['required_gpu_uuid'],
        native_sampler_methods=[],native_sampler_source_controller=pin['controller'],
        native_registration_plan_sha256=protocol.sha(protocol.canonical(plan)),
        native_sampler_environment=dict(python=sys.version,platform=platform.platform(),
            pointer_bytes=ctypes.sizeof(ctypes.c_void_p),memory_struct_bytes=ctypes.sizeof(NvmlReader.Memory),
            utilization_struct_bytes=ctypes.sizeof(NvmlReader.Utilization)),
        scope='Native NVML/scalar-reader/lifecycle qualification only; no Torch/Triton import or explicit CUDA context/allocation/replay call; no inference about internal driver activity')
    checkpoint()
    for backend,method in (('A','same_process_thread'),('B','independent_process')):
        source='thread_adapter.py' if backend=='A' else 'sampler_entry.py'
        sampler=Session(method,plan['registration']['required_gpu_uuid'],directory/backend,'native-'+backend,artifacts,
            pipeline_pin=args.pipeline_pin,pipeline_pin_sha256=identity['pipeline_pin_sha256'],
            expected_source_sha256=pin['controller']['experiments/process-sampler-diagnostic/'+source],
            lock_fd=int(os.environ[gpu_lock.INHERITED_FD]),
            require_capability=lambda:protocol.require_prepared(prepared,plan),
            assert_supervised_worker=gpu_lock.assert_supervised_worker,assert_retained_lock=gpu_lock.assert_retained_for_runtime)
        try:
            ready=sampler.start();begin=time.perf_counter()
            while time.perf_counter()-begin<3.2:time.sleep(.05)
            end=time.perf_counter();observed=sampler.finish(begin,end)
            record['native_sampler_methods'].append(dict(backend=backend,method=method,ready=ready,
                observation=observed,scope='Idle/source-only native startup window, not a GPU performance period'))
            checkpoint()
            # Startup qualifies ABI/readiness/closure, not the coverage outcome
            # that the later GPU study is designed to compare. Preserve gaps.
            from sampler_metrics import finite
            points=observed.get('samples',[])+observed.get('out_of_window_samples',[])
            def valid(point):
                values=[point.get(n) for n in ('utilization_percent','power_watts','memory_used_bytes','temperature_c')]
                return point.get('status')=='valid' and all(finite(v) and v>=0 for v in values) and values[0]<=100
            if observed.get('lifecycle_qualified') is not True or not points or not all(valid(p) for p in points):
                raise ValueError('Native sampler startup/read/stop qualification failed: '+method)
            record['native_sampler_methods'][-1]['abi_valid_points_including_out_of_window']=len(points)
            checkpoint()
        finally:sampler.close()
    record['native_parent_death_fixture']=lifecycle_fixture.qualify(plan,prepared,args,artifacts)
    if record['native_parent_death_fixture'].get('qualified') is not True:
        raise ValueError('Actual Linux parent-death fixture did not qualify')
    if 'torch' in sys.modules or 'triton' in sys.modules:
        raise ValueError('Sampler-only qualification imported a CUDA-capable framework')
    record.update(status='sampler_qualified',gate_passed=True,native_sampler_qualified=True)
    checkpoint()
