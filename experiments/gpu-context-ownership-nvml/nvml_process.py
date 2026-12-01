"""Direct R550 NVML buffers; NVIDIA header disclaimer in vendor/nvml.h."""
import base64
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

CAPACITY=64
FUNCTIONS=('nvmlDeviceGetComputeRunningProcesses_v3','nvmlDeviceGetGraphicsRunningProcesses_v3','nvmlDeviceGetMPSComputeRunningProcesses_v3')
LAYOUT=dict(size=24,alignment=8,pid=0,usedGpuMemory=8,gpuInstanceId=16,computeInstanceId=20,pointer_size=8)
IDENTITY=dict(gpu_uuid='GPU-db5027cb-57e9-388b-012f-f4fb5cb28c2c',driver='550.144.03')

class ProcessInfo(C.Structure):
    _fields_=[('pid',C.c_uint),('usedGpuMemory',C.c_ulonglong),('gpuInstanceId',C.c_uint),('computeInstanceId',C.c_uint)]

def require_abi():
    actual=dict(size=C.sizeof(ProcessInfo),alignment=C.alignment(ProcessInfo),pointer_size=C.sizeof(C.c_void_p),**{n:getattr(ProcessInfo,n).offset for n,_ in ProcessInfo._fields_})
    if sys.byteorder!='little' or actual!=LAYOUT or json.loads(Path(__file__).with_name('abi_layout.json').read_bytes())!=LAYOUT:raise ValueError('Native process ABI differs from C-verified layout')
    return actual

def capture_list(client,name):
    require_abi();buffer=(ProcessInfo*CAPACITY)();count=C.c_uint(CAPACITY);start=time.perf_counter_ns()
    f=client.function(name,C.c_void_p,C.POINTER(C.c_uint),C.POINTER(ProcessInfo));code=int(f(client.handle,C.byref(count),buffer));end=time.perf_counter_ns();raw=bytes(buffer)
    return dict(function=name,status=code,requested_count=CAPACITY,returned_count=count.value,start_ns=start,end_ns=end,buffer_base64=base64.b64encode(raw).decode(),buffer_sha256=hashlib.sha256(raw).hexdigest())

def decode_inventory(value):
    if not isinstance(value,dict) or value.get('layout')!=LAYOUT:raise ValueError('Missing native inventory ABI')
    if value.get('identity')!=IDENTITY:raise ValueError('Native UUID/driver identity differs')
    calls=value.get('calls');rows=[]
    if not isinstance(calls,list) or [x.get('function') for x in calls]!=list(FUNCTIONS):raise ValueError('Missing or reordered native inventory calls')
    previous=None
    for i,call in enumerate(calls):
        if type(call.get('status')) is not int or call['status']!=0 or call.get('requested_count')!=CAPACITY or type(call.get('returned_count')) is not int or not 0<=call['returned_count']<=CAPACITY:raise ValueError('Unavailable/insufficient native inventory result')
        start,end=call.get('start_ns'),call.get('end_ns')
        if type(start) is not int or type(end) is not int or not 0<=start<=end or (previous is not None and start<previous):raise ValueError('Invalid native call envelope')
        previous=end;raw=base64.b64decode(call.get('buffer_base64',''),validate=True)
        if len(raw)!=CAPACITY*24 or hashlib.sha256(raw).hexdigest()!=call.get('buffer_sha256'):raise ValueError('Native buffer bytes differ')
        for j in range(call['returned_count']):
            pid,memory,_,_=struct.unpack_from('<I4xQII',raw,j*24)
            if pid<=0 or memory==(1<<64)-1:raise ValueError('Invalid/unavailable native process row')
            if i:raise ValueError('Graphics or MPS context appears in native inventory')
            rows.append(dict(pid=pid,type='C',process_name='',used_gpu_memory_bytes=memory))
    if len({r['pid'] for r in rows})!=len(rows):raise ValueError('Duplicate native process PID')
    return rows

def synthetic_inventory(rows):
    """Explicit CPU fixture encoder; never called by native collection."""
    calls=[]
    for i,name in enumerate(FUNCTIONS):
        raw=bytearray(CAPACITY*24)
        for j,row in enumerate(rows if i==0 else []):struct.pack_into('<I4xQII',raw,j*24,row['pid'],row['used_gpu_memory_bytes'],0xffffffff,0xffffffff)
        calls.append(dict(function=name,status=0,requested_count=CAPACITY,returned_count=len(rows) if i==0 else 0,start_ns=10+i*10,end_ns=15+i*10,buffer_base64=base64.b64encode(raw).decode(),buffer_sha256=hashlib.sha256(raw).hexdigest()))
    return dict(layout=LAYOUT,identity=IDENTITY,calls=calls,scope='CPU SYNTHETIC FIXTURE')

def sampler_parent_guard():
    parent=os.environ.get('NVML_SAMPLER_PARENT','')
    if sys.platform!='linux' or not parent.isdecimal() or int(parent)<=1 or os.getppid()!=int(parent):raise ValueError('Sampler requires its live observer parent')
    libc=C.CDLL(None,use_errno=True);libc.prctl.argtypes=[C.c_int,C.c_ulong,C.c_ulong,C.c_ulong,C.c_ulong];libc.prctl.restype=C.c_int
    if libc.prctl(1,9,0,0,0):raise OSError(C.get_errno(),'Sampler parent-death guard failed')
    if os.getppid()!=int(parent):raise ValueError('Observer exited while sampler armed its parent guard')
    args=(Path('/proc')/parent/'cmdline').read_bytes().split(b'\0')
    if str(Path(__file__).with_name('cli.py')).encode() not in args or b'_worker' not in args or os.getpgid(0)!=os.getpgid(int(parent)):raise ValueError('Sampler parent is not its observer worker')

def native_sample():
    sampler_parent_guard();require_abi()
    import protocol as k
    from types import SimpleNamespace
    k.require_prepared(k.prepare(k.load_plan(),SimpleNamespace(source_pin=k.ROOT/k.SOURCE_PIN_PATH)),k.load_plan())
    from nvml_observer import _dependency
    m=_dependency(k.ROOT);client=m.NvmlEnergy(k.GPU_UUID);result=dict(status='unavailable',resource={},native_inventory=dict(layout=LAYOUT,calls=[],scope='Sequential dynamic NVML lists; no name/PID translation'))
    try:
        uuid=C.create_string_buffer(96);driver=C.create_string_buffer(96)
        uuid_status=int(client.function('nvmlDeviceGetUUID',C.c_void_p,C.POINTER(C.c_char),C.c_uint)(client.handle,uuid,len(uuid)))
        driver_status=int(client.function('nvmlSystemGetDriverVersion',C.POINTER(C.c_char),C.c_uint)(driver,len(driver)))
        result['identity_calls']=dict(uuid_status=uuid_status,driver_status=driver_status)
        if uuid_status or driver_status:raise ValueError('Native UUID/driver query failed')
        result['native_inventory']['identity']=dict(gpu_uuid=uuid.value.decode('ascii'),driver=driver.value.decode('ascii'))
        if result['native_inventory']['identity']!=IDENTITY:raise ValueError('Native UUID/driver identity differs')
        def query(name,out,selectors=()):
            f=client.function(name,C.c_void_p,*([C.c_uint]*len(selectors)),C.POINTER(type(out)));status=int(f(client.handle,*selectors,C.byref(out)))
            if status:raise ValueError(name+' status '+str(status))
            return out
        util=query('nvmlDeviceGetUtilizationRates',m.NvmlUtilization());mem=query('nvmlDeviceGetMemoryInfo',m.NvmlMemory())
        result['resource']=dict(gpu_utilization_percent=int(util.gpu),memory_utilization_percent=int(util.memory),memory_total_bytes=int(mem.total),memory_used_bytes=int(mem.used),memory_free_bytes=int(mem.free),power_watts=query('nvmlDeviceGetPowerUsage',C.c_uint()).value/1000.,temperature_c=int(query('nvmlDeviceGetTemperature',C.c_uint(),(0,)).value),sm_clock_mhz=int(query('nvmlDeviceGetClockInfo',C.c_uint(),(1,)).value))
        for name in FUNCTIONS:result['native_inventory']['calls'].append(capture_list(client,name))
        result['processes']=decode_inventory(result['native_inventory']);result['status']='valid'
    except Exception as exc:result['error']=dict(type=type(exc).__name__,message=str(exc))
    finally:client.close()
    return result

if __name__=='__main__':
    try:value=native_sample()
    except Exception as exc:value=dict(status='unavailable',error=dict(type=type(exc).__name__,message=str(exc)))
    print(json.dumps(value,sort_keys=True));raise SystemExit(0 if value['status']=='valid' else 1)
