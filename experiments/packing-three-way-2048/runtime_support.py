"""Imported-source clock/sampler support; no GPU/framework import at module scope.

Measurement and full-memory sampler bodies are retained from the completed
paired current-C runtime. Importing this file does not instantiate the sampler.
"""
import ctypes as C
import hashlib
import math
import threading
import time
ELEMENTS=2048*4096
TEMP_LIMIT=64*(1<<20)
PERIOD_LIMIT_SECONDS=180
sha=lambda data:hashlib.sha256(data).hexdigest()

def logical_work(bursts, replays=8, pairs=1152, rows=2048, width=4096):
    if any(type(v) is not int or v <= 0 for v in (bursts, replays, pairs, rows, width)):
        raise ValueError("Work counts must be positive integers")
    calls = bursts * replays * pairs
    return dict(replay_bursts=bursts, graph_replays=bursts * replays, reset_calls=calls,
                norm_calls=calls, normalized_rows=calls * rows,
                modeled_xr_bytes=calls * rows * width * 16,
                traffic_scope="16 modeled X/R bytes per element; weights/cache/extra C rereads excluded; not measured HBM traffic")


class NvmlSampler:
    """Optional, period-bounded one-second ctypes observations, never kernel counters."""
    class Utilization(C.Structure):
        _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]
    class Memory(C.Structure):
        _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]

    def __init__(self, uuid):
        self.samples, self.reason = [], None
        self.stop_event, self.thread = threading.Event(), None
        self.lib, self.handle = None, C.c_void_p()
        try:
            self.lib = C.CDLL("libnvidia-ml.so.1")
            init = self.fn("nvmlInit_v2")
            code = init()
            if code:
                raise RuntimeError("nvmlInit_v2 status " + str(code))
            code = self.fn("nvmlDeviceGetHandleByUUID", C.c_char_p, C.POINTER(C.c_void_p))(uuid.encode(), C.byref(self.handle))
            if code:
                raise RuntimeError("nvmlDeviceGetHandleByUUID status " + str(code))
        except (OSError, AttributeError, RuntimeError) as exc:
            self.reason = type(exc).__name__ + ": " + str(exc)

    def fn(self, name, *arguments):
        function = getattr(self.lib, name)
        function.argtypes, function.restype = list(arguments), C.c_int
        return function

    def read(self, scheduled):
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
        memory = get("nvmlDeviceGetMemoryInfo", self.Memory())
        power = get("nvmlDeviceGetPowerUsage", C.c_uint())
        temperature = get("nvmlDeviceGetTemperature", C.c_uint(), 0)
        clock = get("nvmlDeviceGetClockInfo", C.c_uint(), 1)
        row.update(utilization_percent=float(util.gpu) if util is not None else None,
                   memory_utilization_percent=float(util.memory) if util is not None else None,
                   memory_used_bytes=int(memory.used) if memory is not None else None,
                   memory_total_bytes=int(memory.total) if memory is not None else None,
                   memory_free_bytes=int(memory.free) if memory is not None else None,
                   power_watts=power.value / 1000.0 if power is not None else None,
                   temperature_c=float(temperature.value) if temperature is not None else None,
                   sm_clock_mhz=float(clock.value) if clock is not None else None,
                   query_end_monotonic_seconds=time.perf_counter())
        required = ("utilization_percent", "power_watts", "memory_used_bytes", "temperature_c")
        if any(row[name] is None or not math.isfinite(row[name]) or row[name] < 0 for name in required):
            row["status"] = "partial"
        if row["utilization_percent"] is not None and row["utilization_percent"] > 100:
            row["status"] = "partial"
            row["errors"]["utilization_percent"] = "outside [0,100]"
        return row

    def start(self):
        if self.reason:
            return
        def loop():
            scheduled = time.perf_counter()
            while not self.stop_event.is_set() and len(self.samples) < 512:
                try:
                    self.samples.append(self.read(scheduled))
                except Exception as exc:
                    self.samples.append(dict(status="error", monotonic_seconds=time.perf_counter(), unix_time_seconds=time.time(),
                                             error=type(exc).__name__ + ": " + str(exc)))
                scheduled += 1.0
                self.stop_event.wait(max(0.0, scheduled - time.perf_counter()))
        self.thread = threading.Thread(target=loop, name="period-nvml", daemon=True)
        self.thread.start()

    def finish(self, start, end):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        if self.thread and self.thread.is_alive():
            self.reason = "NVML reader did not stop within two seconds; samples are partial"
        if self.lib is not None and not (self.thread and self.thread.is_alive()):
            try:
                self.fn("nvmlShutdown")()
            except (AttributeError, OSError):
                pass
        snapshot = list(self.samples)
        samples = [row for row in snapshot if start <= row["monotonic_seconds"] <= end]
        if not samples:
            return dict(status="unavailable", reason=self.reason or "No NVML observation within the measured period",
                        samples=[], out_of_window_samples=snapshot, coverage_complete=False, interval_seconds=1)
        timestamps = [row["monotonic_seconds"] for row in samples]
        complete = (not self.reason and all(row["status"] == "valid" for row in samples)
                    and timestamps[0] - start <= 1.5 and end - timestamps[-1] <= 1.5
                    and all(right - left <= 1.5 for left, right in zip(timestamps, timestamps[1:])))
        return dict(status="recorded", interval_seconds=1, samples=samples, sample_count=len(samples),
                    valid_count=sum(row["status"] == "valid" for row in samples), coverage_complete=bool(complete),
                    error=self.reason, period_start_monotonic_seconds=start, period_end_monotonic_seconds=end,
                    scope="One-second NVML polling during this measured period; rolling device observations, not independent hardware-counter samples")


def _memory(torch):
    free, total = torch.cuda.mem_get_info()
    return dict(free_bytes=int(free), total_bytes=int(total), allocated_bytes=int(torch.cuda.memory_allocated()),
                reserved_bytes=int(torch.cuda.memory_reserved()), allocator_peak_bytes=int(torch.cuda.max_memory_allocated()))


def _compare_tensor(torch, observed, expected):
    # A full slot is16MiB BF16. Error path holds an8MiB mask plus32MiB int32
    # argmax input, never the potentially128MiB int64 .nonzero() indices.
    difference = observed.view(torch.int16) != expected.view(torch.int16)
    count = int(difference.sum(dtype=torch.int32).item())
    first = None
    if count:
        index = int(difference.reshape(-1).to(torch.int32).argmax().item())
        row, column = divmod(index, 4096)
        first = dict(row=row, column=column,
                     observed_bits=int(observed.view(torch.int16).reshape(-1)[index].item()) & 65535,
                     expected_bits=int(expected.view(torch.int16).reshape(-1)[index].item()) & 65535)
    del difference
    return count, first


def _codegen(kernel):
    """Preserve bounded actual artifacts without applying q2's candidate gate to reset8."""
    payloads,unavailable = {},{}
    for name in ("ptx","cubin","sass","ttgir"):
        try:
            value = kernel.asm.get(name)
        except Exception as exc:
            if name in ("ptx","cubin"): raise
            unavailable[name] = type(exc).__name__+": "+str(exc)[:300]
            continue
        if value is not None:
            data = value.encode() if isinstance(value,str) else bytes(value)
            if len(data) > 16*(1<<20):
                raise RuntimeError("Compiled artifact exceeds bounded transport size")
            payloads[name] = data
    if not {"ptx","cubin"}.issubset(payloads):
        raise RuntimeError("Actual PTX and cubin are required")
    metadata = dict(num_warps=int(kernel.metadata.num_warps),
                    artifact_sha256={n:sha(v) for n,v in payloads.items()},unavailable=unavailable)
    for name in ("n_regs","n_spills"):
        value = getattr(kernel,name,None)
        if value is not None: metadata[name] = int(value)
    return metadata,payloads


def _measure(torch, graph, stream, bursts, *, rows=2048, telemetry_uuid=None):
    start_event = torch.cuda.Event(enable_timing=True, blocking=False, interprocess=False)
    end_event = torch.cuda.Event(enable_timing=True, blocking=True, interprocess=False)
    stream.synchronize()
    sampler = NvmlSampler(telemetry_uuid) if telemetry_uuid else None
    if sampler:
        sampler.start()
    burst_rows = []
    # One epoch/monotonic correlation outside the timed loop; derived epoch
    # boundaries retain the exact monotonic classification used by NVML.
    clock_correlation = dict(monotonic_seconds=time.perf_counter(), unix_time_seconds=time.time())
    end = None
    # CUDAGraph.replay launches on the CURRENT stream. Explicit event stream
    # arguments alone are insufficient: keep events and all8B replays together.
    with torch.cuda.stream(stream):
        cpu_start, process_start, begin = time.thread_time_ns(), time.process_time_ns(), time.perf_counter()
        try:
            for index in range(bursts):
                if time.perf_counter() - begin > PERIOD_LIMIT_SECONDS:
                    raise TimeoutError("Measured loop exceeded its finite180-second period bound")
                burst_begin = time.perf_counter()
                start_event.record(stream)
                for _ in range(8):
                    graph.replay()
                end_event.record(stream)
                end_event.synchronize()
                elapsed = float(start_event.elapsed_time(end_event)) / 1000.0
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise RuntimeError("Nonpositive/nonfinite R8 CUDA-event interval")
                burst_rows.append(dict(index=index, graph_replays=8, cuda_event_seconds=elapsed,
                                       start_monotonic_seconds=burst_begin, end_monotonic_seconds=time.perf_counter()))
            end = time.perf_counter()
            cpu_ns, process_ns = time.thread_time_ns() - cpu_start, time.process_time_ns() - process_start
        finally:
            telemetry_end = end if end is not None else time.perf_counter()
            telemetry = sampler.finish(begin, telemetry_end) if sampler else dict(status="unavailable", reason="No NVML collection in pilot calibration", coverage_complete=False)
    event_seconds = sum(row["cuda_event_seconds"] for row in burst_rows)
    return dict(**logical_work(bursts, rows=rows), rows=rows, wall_seconds=end - begin, cuda_event_seconds=event_seconds,
                calling_thread_cpu_ns=cpu_ns, process_cpu_ns=process_ns,
                cpu_scope="calling-thread loop including inter-burst bookkeeping; validation/capture/checkpoint excluded",
                period_start_monotonic_seconds=begin, period_end_monotonic_seconds=end, bursts=burst_rows,
                period_start_unix_time_seconds=clock_correlation["unix_time_seconds"] + begin - clock_correlation["monotonic_seconds"],
                period_end_unix_time_seconds=clock_correlation["unix_time_seconds"] + end - clock_correlation["monotonic_seconds"],
                clock_correlation=clock_correlation,
                end_event_constructor_request=dict(enable_timing=True, blocking=True, interprocess=False),
                event_flag_observation="Python constructor invocation; no CUDA event-flags getter used", telemetry=telemetry)
