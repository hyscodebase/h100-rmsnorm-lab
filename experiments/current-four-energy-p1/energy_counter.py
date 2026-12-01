"""NVML field-83 reads and pure timestamp-bound helpers.

This module does not import Torch or query a device at import time. The
NVMLEnergy client only touches NVML when explicitly constructed/called on the
future worker. All counter observations are GPU-wide cumulative millijoules;
the code does not assert an accuracy or physical sensor integration interval.
"""

import ctypes as C
import math
import shutil
import subprocess
import time


ENERGY_FIELD_ID = 83
NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION = 83
UNSIGNED_VALUE_FIELDS = {1: "uiVal", 2: "ulVal", 3: "ullVal"}
NS_PER_S = 1_000_000_000
MAX_CLOCK_OFFSET_SPREAD_NS = 1_000_000
MAX_TIMESTAMP_PADDING_NS = 50_000_000
BOUNDARY_POWER_ASSUMPTION_W = 1000.0
RESOURCE_QUERY_TIMEOUT_S = 1.0


class NvmlValue(C.Union):
    _fields_ = [
        ("dVal", C.c_double),
        ("siVal", C.c_int),
        ("uiVal", C.c_uint),
        ("ulVal", C.c_ulong),
        ("ullVal", C.c_ulonglong),
        ("sllVal", C.c_longlong),
    ]


class NvmlFieldValue(C.Structure):
    _fields_ = [
        ("fieldId", C.c_uint),
        ("scopeId", C.c_uint),
        ("timestamp", C.c_longlong),
        ("latencyUsec", C.c_longlong),
        ("valueType", C.c_int),
        ("nvmlReturn", C.c_int),
        ("value", NvmlValue),
    ]


class NvmlUtilization(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class NvmlMemory(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


def _integer(value):
    return type(value) is int


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def clock_sandwich():
    """Capture perf-counter bounds around one realtime observation."""
    before = time.perf_counter_ns()
    realtime = time.time_ns()
    after = time.perf_counter_ns()
    return {"monotonic_before_ns": before, "realtime_ns": realtime,
            "monotonic_after_ns": after}


def _classify_status(api_status, field_status, value_type):
    if type(api_status) is not int:
        return "invalid_api_status_type"
    if api_status != 0:
        return "api_error"
    if type(field_status) is not int:
        return "invalid_field_status_type"
    if field_status != 0:
        return "field_error"
    if type(value_type) is not int:
        return "invalid_value_type"
    if value_type not in UNSIGNED_VALUE_FIELDS:
        return "unexpected_value_type"
    return "valid"


def reading_status(endpoint):
    """Return a nonthrowing public endpoint status and explicit failure reasons."""
    if not isinstance(endpoint, dict):
        return {"status": "inconclusive", "reasons": ["endpoint_missing"]}
    status = _classify_status(endpoint.get("api_status"), endpoint.get("field_status"),
                              endpoint.get("value_type"))
    if status != "valid":
        reason = status
        if status == "api_error":
            reason += ":" + str(endpoint.get("api_status"))
        elif status == "field_error":
            reason += ":" + str(endpoint.get("field_status"))
        return {"status": "inconclusive", "reasons": [reason]}
    if type(endpoint.get("field_id")) is not int or endpoint.get("field_id") != ENERGY_FIELD_ID:
        return {"status": "inconclusive", "reasons": ["unexpected_field_id"]}
    if (endpoint.get("status") != "valid" or not _integer(endpoint.get("energy_mj"))
            or endpoint.get("energy_mj", -1) < 0 or not _integer(endpoint.get("timestamp_us"))
            or endpoint.get("timestamp_us", 0) <= 0 or not _integer(endpoint.get("latency_usec"))
            or endpoint.get("latency_usec", -1) < 0):
        return {"status": "inconclusive", "reasons": ["endpoint_payload_invalid"]}
    return {"status": "valid", "reasons": []}


def delta_mj(opening, closing):
    """Return a preserved status plus the counter delta when it advances."""
    if not isinstance(opening, dict) or not isinstance(closing, dict):
        return {"status": "endpoint_missing", "delta_mj": None}
    if (reading_status(opening)["status"] != "valid"
            or reading_status(closing)["status"] != "valid"):
        return {"status": "endpoint_invalid", "delta_mj": None}
    first, last = opening.get("energy_mj"), closing.get("energy_mj")
    if not _integer(first) or not _integer(last) or first < 0 or last < 0:
        return {"status": "energy_value_invalid", "delta_mj": None}
    if last < first:
        return {"status": "counter_decreased", "delta_mj": None}
    if last == first:
        return {"status": "counter_nonadvancing", "delta_mj": None}
    return {"status": "valid", "delta_mj": last - first}


def _valid_sandwich(value):
    return (isinstance(value, dict)
            and all(_integer(value.get(k)) for k in ("monotonic_before_ns", "realtime_ns", "monotonic_after_ns"))
            and value["monotonic_before_ns"] > 0
            and value["monotonic_before_ns"] <= value["monotonic_after_ns"]
            and value["realtime_ns"] > 0)


def clock_offset_bounds(endpoints):
    """Map CPU epoch timestamps to perf_counter ns using a conservative envelope."""
    try:
        clocks = [endpoint[key] for endpoint in endpoints for key in ("clock_before", "clock_after")]
    except (TypeError, KeyError):
        return {"status": "clock_missing", "offset_low_ns": None, "offset_high_ns": None,
                "offset_spread_ns": None}
    if not clocks or not all(_valid_sandwich(clock) for clock in clocks):
        return {"status": "clock_invalid", "offset_low_ns": None, "offset_high_ns": None,
                "offset_spread_ns": None}
    for left, right in zip(clocks, clocks[1:]):
        if (left["realtime_ns"] >= right["realtime_ns"]
                or left["monotonic_after_ns"] > right["monotonic_before_ns"]):
            return {"status": "clock_order_invalid", "offset_low_ns": None,
                    "offset_high_ns": None, "offset_spread_ns": None}
    lows = [clock["realtime_ns"] - clock["monotonic_after_ns"] for clock in clocks]
    highs = [clock["realtime_ns"] - clock["monotonic_before_ns"] for clock in clocks]
    # The conservative envelope spans the lowest possible offset to the
    # highest possible offset. Reversing these terms can yield a negative
    # width and silently miss realtime-clock drift.
    offset_low, offset_high = min(lows), max(highs)
    spread = offset_high - offset_low
    if spread > MAX_CLOCK_OFFSET_SPREAD_NS:
        return {"status": "clock_offset_unstable", "offset_low_ns": offset_low,
                "offset_high_ns": offset_high, "offset_spread_ns": spread}
    return {"status": "valid", "offset_low_ns": offset_low, "offset_high_ns": offset_high,
            "offset_spread_ns": spread}


def timestamp_interval_ns(timestamp_us, offset_low_ns, offset_high_ns):
    """Bound a microsecond CPU epoch timestamp after realtime/perf mapping."""
    if (not _integer(timestamp_us) or timestamp_us <= 0
            or not _integer(offset_low_ns) or not _integer(offset_high_ns)
            or offset_low_ns > offset_high_ns):
        return None
    epoch_ns = timestamp_us * 1000
    # timestamp has one-microsecond units; retain the full [0,999] ns bin.
    return [epoch_ns - offset_high_ns, epoch_ns + 999 - offset_low_ns]


def api_envelope_padding_ns(opening, closing, work_start_ns, work_end_ns):
    """Separate full API-call envelope from the primary field-timestamp bound."""
    if (not _integer(work_start_ns) or not _integer(work_end_ns)
            or work_start_ns > work_end_ns):
        return None
    vals = (opening.get("api_call_start_ns"), opening.get("api_call_end_ns"),
            closing.get("api_call_start_ns"), closing.get("api_call_end_ns"))
    if not all(_integer(value) for value in vals):
        return None
    os_, oe, cs, ce = vals
    if not (os_ <= oe <= work_start_ns <= work_end_ns <= cs <= ce):
        return None
    return (work_start_ns - os_) + (ce - work_end_ns)


def sensitivity_bounds(delta_energy_mj, padding_ns, *, rows,
                       assumed_power_w=BOUNDARY_POWER_ASSUMPTION_W):
    """Gross and boundary-sensitivity work-energy interval; not sensor accuracy."""
    if (not _integer(delta_energy_mj) or delta_energy_mj <= 0
            or not _integer(padding_ns) or padding_ns < 0
            or not _integer(rows) or rows <= 0 or not _finite(assumed_power_w) or assumed_power_w < 0):
        return {"status": "invalid_inputs"}
    gross_j = delta_energy_mj / 1000.0
    boundary_j = float(assumed_power_w) * (padding_ns / NS_PER_S)
    lower_j = max(0.0, gross_j - boundary_j)
    return {"status": "valid", "gross_gpu_energy_j": gross_j,
            "assumed_boundary_energy_upper_j": boundary_j,
            "work_energy_lower_j": lower_j, "work_energy_upper_j": gross_j,
            "gross_joules_per_row": gross_j / rows,
            "work_joules_per_row_lower": lower_j / rows,
            "work_joules_per_row_upper": gross_j / rows,
            "assumption_power_w": float(assumed_power_w), "assumption_only": True}


def validate_pair(opening, closing, work_start_ns, work_end_ns, *, expected_rows,
                  max_padding_ns=MAX_TIMESTAMP_PADDING_NS):
    """Validate field timestamps around synchronized work, preserving every failure reason.

    The API call envelope is recorded separately and never substitutes for the
    field-sample timestamps. Returned intervals do not assert the sensor's
    physical integration interval or accuracy.
    """
    result = {"status": None, "delta_mj": None, "timestamp_padding_ns": None,
              "api_envelope_padding_ns": None, "opening_sample_interval_ns": None,
              "closing_sample_interval_ns": None, "clock_mapping": None,
              "sensitivity": None}
    delta = delta_mj(opening, closing)
    if delta["status"] != "valid":
        result["status"] = "inconclusive"
        result["reason"] = delta["status"]
        return result
    result["delta_mj"] = delta["delta_mj"]
    if (not _integer(work_start_ns) or not _integer(work_end_ns)
            or work_start_ns <= 0 or work_end_ns <= work_start_ns):
        result.update(status="inconclusive", reason="work_bounds_invalid")
        return result
    clock = clock_offset_bounds((opening, closing))
    result["clock_mapping"] = clock
    if clock["status"] != "valid":
        result.update(status="inconclusive", reason=clock["status"])
        return result
    for endpoint in (opening, closing):
        start, end = endpoint.get("api_call_start_ns"), endpoint.get("api_call_end_ns")
        before, after = endpoint.get("clock_before"), endpoint.get("clock_after")
        if (not _integer(start) or not _integer(end) or start <= 0 or end < start
                or not _valid_sandwich(before) or not _valid_sandwich(after)
                or before["monotonic_after_ns"] > start or end > after["monotonic_before_ns"]):
            result.update(status="inconclusive", reason="api_clock_bracket_invalid")
            return result
    if not (opening["api_call_end_ns"] <= work_start_ns
            and work_end_ns <= closing["api_call_start_ns"]):
        result.update(status="inconclusive", reason="api_work_order_invalid")
        return result
    first_us, last_us = opening.get("timestamp_us"), closing.get("timestamp_us")
    if not _integer(first_us) or not _integer(last_us) or first_us <= 0 or last_us <= first_us:
        result.update(status="inconclusive", reason="timestamp_nonadvancing")
        return result
    first_interval = timestamp_interval_ns(first_us, clock["offset_low_ns"], clock["offset_high_ns"])
    last_interval = timestamp_interval_ns(last_us, clock["offset_low_ns"], clock["offset_high_ns"])
    result["opening_sample_interval_ns"] = first_interval
    result["closing_sample_interval_ns"] = last_interval
    if first_interval[0] > opening["api_call_end_ns"] or last_interval[0] > closing["api_call_end_ns"]:
        result.update(status="inconclusive", reason="sample_after_query")
        return result
    if not (first_interval[1] <= work_start_ns <= work_end_ns <= last_interval[0]):
        result.update(status="inconclusive", reason="field_samples_do_not_bracket_work")
        return result
    padding = (work_start_ns - first_interval[0]) + (last_interval[1] - work_end_ns)
    result["timestamp_padding_ns"] = padding
    result["api_envelope_padding_ns"] = api_envelope_padding_ns(opening, closing, work_start_ns, work_end_ns)
    if type(max_padding_ns) is not int or max_padding_ns < 0:
        result.update(status="inconclusive", reason="padding_limit_invalid")
        return result
    if padding > max_padding_ns:
        result.update(status="inconclusive", reason="timestamp_padding_exceeds_limit")
        return result
    bounds = sensitivity_bounds(delta["delta_mj"], padding, rows=expected_rows)
    if bounds.get("status") != "valid":
        result.update(status="inconclusive", reason="energy_normalization_invalid")
        return result
    result["sensitivity"] = bounds
    result["status"] = "valid"
    result["reason"] = None
    return result


class NvmlEnergy:
    """Explicit H100-specific NVML handle; no construction at module import."""

    def __init__(self, device_uuid):
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.handle = C.c_void_p()
        self.initialized = False
        init = self.function("nvmlInit_v2")
        status = int(init())
        if status != 0:
            raise RuntimeError("nvmlInit_v2 failed with status %d" % status)
        self.initialized = True
        if not isinstance(device_uuid, str) or not device_uuid.startswith("GPU-"):
            self.close()
            raise ValueError("A literal GPU UUID is required for NVML device matching")
        try:
            by_uuid = self.function("nvmlDeviceGetHandleByUUID", C.c_char_p, C.POINTER(C.c_void_p))
            status = int(by_uuid(device_uuid.encode("ascii"), C.byref(self.handle)))
        except (AttributeError, UnicodeEncodeError):
            self.close()
            raise RuntimeError("NVML UUID handle lookup is unavailable") from None
        if status != 0:
            self.close()
            raise RuntimeError("NVML UUID lookup failed with status %d" % status)

    def function(self, name, *argtypes):
        function = getattr(self.lib, name)
        function.argtypes = argtypes
        function.restype = C.c_int
        return function

    def read_endpoint(self):
        """Return one raw field-83 value plus its timestamp and call envelope."""
        before = clock_sandwich()
        started = time.perf_counter_ns()
        value = NvmlFieldValue(fieldId=NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION)
        try:
            query = self.function("nvmlDeviceGetFieldValues", C.c_void_p, C.c_int,
                                  C.POINTER(NvmlFieldValue))
        except AttributeError:
            api_status = "missing_symbol"
        else:
            api_status = int(query(self.handle, 1, C.byref(value)))
        ended = time.perf_counter_ns()
        after = clock_sandwich()
        field_status = int(value.nvmlReturn) if api_status == 0 else None
        value_type = int(value.valueType) if api_status == 0 else None
        returned_field_id = int(value.fieldId) if api_status == 0 else None
        status = _classify_status(api_status, field_status, value_type)
        if status == "valid" and returned_field_id != NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION:
            status = "unexpected_field_id"
        energy = (int(getattr(value.value, UNSIGNED_VALUE_FIELDS[value_type]))
                  if status == "valid" else None)
        return {"field_id": returned_field_id, "requested_field_id": ENERGY_FIELD_ID, "api_status": api_status,
                "field_status": field_status, "value_type": value_type, "status": status,
                "energy_mj": energy,
                "timestamp_us": int(value.timestamp) if api_status == 0 else None,
                "latency_usec": int(value.latencyUsec) if api_status == 0 else None,
                "api_call_start_ns": started, "api_call_end_ns": ended,
                "clock_before": before, "clock_after": after}

    def resource_snapshot(self):
        """Collect non-boundary, point-in-time NVML context and process inventory."""
        start = time.perf_counter_ns()
        result = {"status": "recorded", "scope": "serialized point observations outside energy/work boundaries",
                  "fields": {}, "errors": {}, "processes": {}}

        def call(name, argtypes, output):
            try:
                # Every NVML device-query API takes the device handle first.
                fn = self.function(name, C.c_void_p, *argtypes, C.POINTER(type(output)))
            except AttributeError:
                result["errors"][name] = "missing_symbol"
                return None
            code = int(fn(self.handle, C.byref(output)))
            if code != 0:
                result["errors"][name] = code
                return None
            return output

        util = call("nvmlDeviceGetUtilizationRates", (), NvmlUtilization())
        if util is not None:
            result["fields"].update(gpu_utilization_percent=int(util.gpu),
                                     memory_utilization_percent=int(util.memory))
        memory = call("nvmlDeviceGetMemoryInfo", (), NvmlMemory())
        if memory is not None:
            result["fields"].update(memory_total_bytes=int(memory.total),
                                     memory_free_bytes=int(memory.free), memory_used_bytes=int(memory.used))
        for key, function_name, argtypes, output, scale in (
                ("power_watts", "nvmlDeviceGetPowerUsage", (), C.c_uint(), 1000.0),
                ("temperature_c", "nvmlDeviceGetTemperature", (C.c_uint,), C.c_uint(), 1.0),
                ("sm_clock_mhz", "nvmlDeviceGetClockInfo", (C.c_uint,), C.c_uint(), 1.0)):
            try:
                fn = self.function(function_name, C.c_void_p, *argtypes, C.POINTER(type(output)))
            except AttributeError:
                result["errors"][function_name] = "missing_symbol"
                continue
            selector = (0,) if key == "temperature_c" else ((1,) if key == "sm_clock_mhz" else ())
            value = output
            code = int(fn(self.handle, *selector, C.byref(value)))
            if code == 0:
                result["fields"][key] = float(value.value) / scale
            else:
                result["errors"][function_name] = code

        query_start = time.perf_counter_ns()
        binary = shutil.which("nvidia-smi")
        if binary is None:
            result["processes"] = {"status": "unavailable", "reason": "nvidia-smi not found"}
        else:
            try:
                proc = subprocess.run([binary, "--query-compute-apps=pid,used_gpu_memory",
                                       "--format=csv,noheader,nounits"], check=False,
                                      capture_output=True, text=True, timeout=RESOURCE_QUERY_TIMEOUT_S)
                if proc.returncode != 0:
                    result["processes"] = {"status": "error", "returncode": proc.returncode,
                                            "stderr": proc.stderr[-1000:]}
                else:
                    processes = []
                    text = proc.stdout.strip()
                    if text and "no running processes" not in text.lower():
                        for line in text.splitlines():
                            parts = [part.strip() for part in line.split(",")]
                            if len(parts) != 2 or not all(part.isdigit() for part in parts):
                                raise ValueError("Unexpected nvidia-smi process row")
                            processes.append({"pid": int(parts[0]), "used_gpu_memory_mib": int(parts[1])})
                    result["processes"] = {"status": "recorded", "available": True,
                                            "rows": processes, "source": "nvidia-smi query-compute-apps"}
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                result["processes"] = {"status": "error", "reason": type(exc).__name__}
        result["processes"]["query_start_ns"] = query_start
        result["processes"]["query_end_ns"] = time.perf_counter_ns()
        result["query_start_ns"] = start
        result["query_end_ns"] = time.perf_counter_ns()
        return result

    def close(self):
        if getattr(self, "initialized", False):
            try:
                shutdown = self.function("nvmlShutdown")
                shutdown()
            finally:
                self.initialized = False


def resource_process_admissible(snapshot, *, own_pid):
    """External process evidence is a gate; unavailable process inventory fails closed."""
    processes = snapshot.get("processes", {}) if isinstance(snapshot, dict) else {}
    if processes.get("status") != "recorded" or processes.get("available") is not True:
        return {"eligible": False, "status": "process_inventory_unavailable"}
    rows = processes.get("rows")
    if not isinstance(rows, list) or not _integer(own_pid) or own_pid <= 0:
        return {"eligible": False, "status": "process_inventory_invalid"}
    external = [row for row in rows if row.get("pid") != own_pid]
    return {"eligible": not external,
            "status": "clear" if not external else "external_compute_process_present",
            "external_processes": external}
