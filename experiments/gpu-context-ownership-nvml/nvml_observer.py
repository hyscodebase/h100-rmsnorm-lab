"""NVML resource points and literal nvidia-smi XML process observations.

No CUDA/Torch import and no process-structure ABI guesses. NVML scalar/resource
prototypes are reused from the byte-pinned, CPU-reviewed field-83 helper; this
diagnostic never calls an energy query.
"""
import ctypes as C
import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
DEPENDENCY = "experiments/current-four-energy-p1/energy_counter.py"
DEPENDENCY_SHA256 = "98db5e5106e1728ee14200488a9f164631ae363925e929246e831be5333be788"
GIB = 1 << 30


def parse_inventory(raw, gpu_uuid, driver):
    """Parse one GPU's actual XML, retaining process type and reported PID."""
    tree = ET.fromstring(raw)
    devices = tree.findall("gpu")
    if len(devices) != 1 or tree.findtext("driver_version") != driver:
        raise ValueError("XML must describe exactly the pinned GPU/driver")
    gpu = devices[0]
    if gpu.findtext("uuid") != gpu_uuid or gpu.find("processes") is None:
        raise ValueError("XML UUID/process inventory is missing or different")
    rows = []
    for item in gpu.findall("processes/process_info"):
        pid, kind, name, used = (item.findtext(key) for key in ("pid", "type", "process_name", "used_memory"))
        match = re.fullmatch(r"([0-9]+) MiB", used or "")
        if (not pid or not pid.isdecimal() or int(pid) <= 0 or not kind or item.find("process_name") is None or not isinstance(name,str) or not match):
            raise ValueError("XML contains an unknown process row or memory unit")
        rows.append(dict(pid=int(pid), type=kind, process_name=name,
                         used_gpu_memory_bytes=int(match[1]) * (1 << 20)))
    if len({row["pid"] for row in rows}) != len(rows):
        raise ValueError("XML contains duplicate reported process PIDs")
    return rows


def require_inventory(sample, *, owner=None, allocation_bytes=None, empty=False):
    """Behavioral singleton gate; never translate a reported PID to a local PID."""
    if sample.get("status") != "valid":
        raise ValueError("Resource/process inventory unavailable")
    rows = sample.get("processes")
    if not isinstance(rows, list):
        raise ValueError("Process inventory is not a list")
    if empty:
        if rows:
            raise ValueError("GPU process inventory is not empty")
        return None
    if len(rows) != 1:
        raise ValueError("Exactly one GPU process is required")
    row = rows[0]
    if (row.get("type") != "C" or "mps" in str(row.get("process_name", "")).lower()
            or type(row.get("pid")) is not int or row["pid"] <= 0
            or not isinstance(row.get("process_name"), str)):
        raise ValueError("Unknown, graphics, MPS, or malformed process context")
    if owner is not None and (row["pid"], row["process_name"]) != tuple(owner):
        raise ValueError("GPU context identity changed or another process appeared")
    if (type(allocation_bytes) is not int or type(row.get("used_gpu_memory_bytes")) is not int
            or not allocation_bytes <= row["used_gpu_memory_bytes"] <= allocation_bytes + 3 * GIB):
        raise ValueError("Reported process memory is outside allocation plus 3 GiB")
    return row["pid"], row["process_name"]


def _dependency(root):
    path = Path(root) / DEPENDENCY
    if hashlib.sha256(path.read_bytes()).hexdigest() != DEPENDENCY_SHA256:
        raise ValueError("Pinned NVML resource helper changed")
    spec = importlib.util.spec_from_file_location("_context_owner_nvml_resource_dependency", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Observer:
    def __init__(self,gpu_uuid,driver,*,root=ROOT):
        import protocol as k
        if gpu_uuid!=k.GPU_UUID or driver!=k.GPU_DRIVER:raise ValueError('Pinned device differs')
        self.uuid,self.driver=gpu_uuid,driver
    def close(self):pass
    def sample(self):
        import os,sys,base64,json
        from nvml_process import decode_inventory
        start=time.perf_counter_ns();result=dict(perf_counter_ns=start,query_start_ns=start,unix_time_ns=time.time_ns(),status='unavailable',gpu_uuid=self.uuid,driver=self.driver,processes=[],resource={},scope='Serialized NVML point lists; no interval average or PID translation')
        env=dict(os.environ);env['NVML_SAMPLER_PARENT']=str(os.getpid())
        try:
            q=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('nvml_process.py'))],capture_output=True,env=env,timeout=5)
            result['sampler_transport']=dict(returncode=q.returncode,stdout=q.stdout.decode('utf-8','replace'),stderr=q.stderr.decode('utf-8','replace'));value=json.loads(q.stdout)
            for name in ('resource','native_inventory'):
                if name in value:result[name]=value[name]
            if q.returncode!=0 or value.get('status')!='valid':raise ValueError('Native sampler unavailable: '+str(value.get('error')))
            result['processes']=decode_inventory(value['native_inventory']);result['status']='valid'
        except subprocess.TimeoutExpired as exc:
            result['sampler_transport']=dict(timed_out=True,partial_stdout_base64=base64.b64encode(exc.stdout or b'').decode(),partial_stderr_base64=base64.b64encode(exc.stderr or b'').decode());result['error']=dict(type=type(exc).__name__,message=str(exc))
        except Exception as exc:result['error']=dict(type=type(exc).__name__,message=str(exc))
        result['query_end_ns']=time.perf_counter_ns()
        if result['status']=='valid' and result['query_end_ns']-start>5_000_000_000:
            result['status']='unavailable';result['error']=dict(type='QueryEnvelopeExceeded',message='Whole native query envelope exceeded5s')
        return result
