"""Internal prospective NVML reader. No Torch/Triton/CUDA/process entry point.

Copied scalar ABI/field handling from the qualified historical Python collector;
adds identical per-function host envelopes for both future sampler arms. A
caller capability check must pass before loading NVML. This file has no actual
native sampler qualification and is not imported by the active study.
"""
import ctypes as C
import math
import time
import hashlib
import os
from pathlib import Path

def mapped_nvml_library():
    """Observational backing-file provenance only; never loads or queries NVML."""
    try:
        text=Path('/proc/self/maps').read_text()
        if len(text.encode())>4*(1<<20):raise ValueError('Process maps byte bound exceeded')
        paths={}
        for line in text.splitlines():
            fields=line.split(maxsplit=5)
            if len(fields)==6 and fields[5].startswith('/') and Path(fields[5]).name.startswith('libnvidia-ml.so'):
                paths.setdefault(fields[5],set()).add((fields[3],fields[4]))
        records=[]
        for name,identities in sorted(paths.items()):
            path=Path(name);info=path.stat()
            if info.st_size>64*(1<<20):raise ValueError('NVML backing-file byte bound exceeded')
            records.append(dict(mapped_path=name,resolved_path=str(path.resolve()),size_bytes=info.st_size,
                pathname_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                pathname_matches_maps_identity=all(int(inode)==info.st_ino and tuple(int(part,16) for part in device.split(':'))==(os.major(info.st_dev),os.minor(info.st_dev)) for device,inode in identities)))
        return dict(status='recorded',libraries=records,scope='Observed mapped backing-file identity, not mapped memory bytes or a new eligibility criterion')
    except (OSError,ValueError) as exc:
        return dict(status='unavailable',reason=type(exc).__name__+': '+str(exc)[:512])


class NvmlReader:
    """Optional, period-bounded one-second ctypes observations, never kernel counters."""
    class Utilization(C.Structure):
        _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]
    class Memory(C.Structure):
        _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]

    def __init__(self, uuid, *, require_capability, event_sink=None, profile="full_scalar"):
        require_capability()  # Must precede dynamic-library loading or queries.
        if profile not in ("full_scalar", "omit_memory_info"):
            raise ValueError("Explicit supported query profile required")
        self.profile = profile
        self.reason, self.trace, self.initialized = None, [], False
        self.event_sink,self.active_call=event_sink,None
        self.lib, self.handle = None, C.c_void_p()
        try:
            self.lib = C.CDLL("libnvidia-ml.so.1")
            self.library_mapping=mapped_nvml_library()
            init = self.fn("nvmlInit_v2")
            code = init()
            if code:
                raise RuntimeError("nvmlInit_v2 status " + str(code))
            self.initialized = True
            code = self.fn("nvmlDeviceGetHandleByUUID", C.c_char_p, C.POINTER(C.c_void_p))(uuid.encode(), C.byref(self.handle))
            if code:
                raise RuntimeError("nvmlDeviceGetHandleByUUID status " + str(code))
        except (OSError, AttributeError, RuntimeError) as exc:
            self.reason = type(exc).__name__ + ": " + str(exc)

    def fn(self, name, *arguments):
        function = getattr(self.lib, name)
        function.argtypes, function.restype = list(arguments), C.c_int
        def traced(*values):
            begin=time.perf_counter();status=None;error=None
            self.active_call=dict(function=name,start_monotonic_seconds=begin)
            if self.event_sink:self.event_sink(dict(phase='start',**self.active_call))
            try:
                status=int(function(*values));return status
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc)[:512];raise
            finally:
                observed=dict(function=name,start_monotonic_seconds=begin,
                    end_monotonic_seconds=time.perf_counter(),status=status,error=error)
                self.trace.append(observed)
                try:
                    if self.event_sink:self.event_sink(dict(phase='end',**observed))
                finally:self.active_call=None
        return traced

    def read(self, scheduled):
        if self.reason:raise RuntimeError(self.reason)
        self.trace=[]
        row = dict(monotonic_seconds=time.perf_counter(), unix_time_seconds=time.time(),
                   scheduled_monotonic_seconds=scheduled,
                   status="valid", errors={}, function_statuses={})
        def get(name, value, *enums):
            try:
                function = self.fn(name, C.c_void_p, *([C.c_uint] * len(enums)), C.POINTER(type(value)))
                status = int(function(self.handle, *enums, C.byref(value)))
                row["function_statuses"][name] = status
                if status:
                    row["errors"][name] = "NVML status " + str(status)
                    return None
                return value
            except (AttributeError, OSError) as exc:
                row["errors"][name] = type(exc).__name__ + ": " + str(exc)
                return None
        util = get("nvmlDeviceGetUtilizationRates", self.Utilization())
        memory = get("nvmlDeviceGetMemoryInfo", self.Memory()) if self.profile == "full_scalar" else None
        power = get("nvmlDeviceGetPowerUsage", C.c_uint())
        temperature = get("nvmlDeviceGetTemperature", C.c_uint(), 0)
        clock = get("nvmlDeviceGetClockInfo", C.c_uint(), 1)
        row.update(sample_profile=self.profile,
                   memory_info_policy="sampled_each_query" if self.profile == "full_scalar" else "omitted_by_design",
                   utilization_percent=float(util.gpu) if util is not None else None,
                   memory_utilization_percent=float(util.memory) if util is not None else None,
                   memory_used_bytes=int(memory.used) if memory is not None else None,
                   memory_total_bytes=int(memory.total) if memory is not None else None,
                   memory_free_bytes=int(memory.free) if memory is not None else None,
                   power_watts=power.value / 1000.0 if power is not None else None,
                   temperature_c=float(temperature.value) if temperature is not None else None,
                   sm_clock_mhz=float(clock.value) if clock is not None else None,
                   query_end_monotonic_seconds=time.perf_counter())
        required = ("utilization_percent", "power_watts", "temperature_c")
        if self.profile == "full_scalar": required += ("memory_used_bytes",)
        if any(row[name] is None or not math.isfinite(row[name]) or row[name] < 0 for name in required):
            row["status"] = "partial"
        if row["utilization_percent"] is not None and row["utilization_percent"] > 100:
            row["status"] = "partial"
            row["errors"]["utilization_percent"] = "outside [0,100]"
        row["function_envelopes"]=list(self.trace)
        row["function_envelope_scope"]="Host wrapper intervals include Python/scheduling/C call; not isolated NVML API latency"
        return row

    def close(self):
        if self.initialized:
            try:
                code=self.fn('nvmlShutdown')()
                if code:raise RuntimeError('nvmlShutdown status '+str(code))
            finally:self.initialized=False
