"""Pure CPU tests for NVML field-83 timestamp and sensitivity logic."""

import importlib.util
import ctypes as C
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("energy_counter_tests", HERE / "energy_counter.py")
ec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ec)


def endpoint(*, timestamp_us, energy_mj, call_start, call_end, api_status=0, field_status=0, value_type=2):
    offset = 1_000_000_000
    def sandwich(center):
        before, after = center - 100_000, center + 100_000
        return {"monotonic_before_ns": before, "realtime_ns": before + offset + 50_000,
                "monotonic_after_ns": after, "_offset_note": "realtime observation lies within bracket"}
    return {"field_id": 83, "api_status": api_status, "field_status": field_status,
            "value_type": value_type, "status": "valid", "energy_mj": energy_mj,
            "timestamp_us": timestamp_us, "latency_usec": 25,
            "api_call_start_ns": call_start, "api_call_end_ns": call_end,
            "clock_before": sandwich(call_start - 200_000),
            "clock_after": sandwich(call_end + 200_000)}


def pair(*, work_start=1_120_000_000, work_end=1_480_000_000,
         close_start=1_499_000_000, close_end=1_500_000_000):
    opening = endpoint(timestamp_us=2_100_000, energy_mj=1_000_000,
                       call_start=1_100_000_000, call_end=1_100_500_000)
    closing = endpoint(timestamp_us=2_499_900, energy_mj=1_015_000,
                       call_start=close_start, call_end=close_end)
    return opening, closing, work_start, work_end


class EnergyCounterTests(unittest.TestCase):
    def test_field_status_and_unsigned_value_types_fail_closed(self):
        good, bad, *_ = pair()
        self.assertEqual(ec.reading_status(good), {"status":"valid", "reasons":[]})
        for changes in ({"api_status":7}, {"field_status":7}, {"value_type":99},
                        {"api_status":False}, {"field_status":False}, {"value_type":True},
                        {"field_id":82}, {"field_id":True},
                        {"energy_mj":-1}, {"timestamp_us":0}, {"latency_usec":-1}):
            changed = dict(good, **changes)
            self.assertEqual(ec.reading_status(changed)["status"], "inconclusive")
        missing_id = dict(good); missing_id.pop("field_id")
        self.assertEqual(ec.reading_status(missing_id)["reasons"], ["unexpected_field_id"])
        self.assertEqual(ec.delta_mj(good, good)["status"], "counter_nonadvancing")
        self.assertEqual(ec.delta_mj(bad, dict(bad, energy_mj=999_999))["status"], "counter_decreased")

    def test_valid_field_timestamp_brackets_work_and_keeps_api_envelope_separate(self):
        opening, closing, start, end = pair()
        result = ec.validate_pair(opening, closing, start, end, expected_rows=1000)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["delta_mj"], 15000)
        self.assertLessEqual(result["timestamp_padding_ns"], 50_000_000)
        self.assertGreaterEqual(result["api_envelope_padding_ns"], 0)
        self.assertEqual(result["sensitivity"]["gross_gpu_energy_j"], 15.0)
        self.assertEqual(result["sensitivity"]["assumed_boundary_energy_upper_j"],
                         1000.0 * result["timestamp_padding_ns"] / 1_000_000_000)
        self.assertNotIn("accuracy", result["sensitivity"])
        # An arbitrarily long query envelope is recorded independently. It does
        # not replace a valid, tightly bracketed field-timestamp pair.
        slow_close = dict(closing, api_call_start_ns=1_499_000_000, api_call_end_ns=1_800_000_000)
        slow_close["clock_after"] = {"monotonic_before_ns":1_800_200_000,
             "realtime_ns":2_800_250_000,"monotonic_after_ns":1_800_300_000}
        result2 = ec.validate_pair(opening, slow_close, start, end, expected_rows=1000)
        self.assertEqual(result2["status"], "valid")

    def test_timestamp_padding_limit_and_field_order_are_enforced(self):
        opening, closing, _, _ = pair()
        over = ec.validate_pair(opening, closing, 1_110_000_000, 1_450_000_000, expected_rows=1000)
        self.assertEqual(over["status"], "inconclusive")
        self.assertEqual(over["reason"], "timestamp_padding_exceeds_limit")
        work_before_open = ec.validate_pair(opening, closing, 1_090_000_000, 1_480_000_000, expected_rows=1000)
        self.assertEqual(work_before_open["status"], "inconclusive")
        self.assertIn(work_before_open["reason"], ("field_samples_do_not_bracket_work", "api_work_order_invalid"))
        bad_clock = dict(opening, clock_after={"monotonic_before_ns":1, "realtime_ns":1, "monotonic_after_ns":2})
        self.assertEqual(ec.validate_pair(bad_clock, closing, 1_120_000_000, 1_480_000_000,
                                          expected_rows=1000)["status"], "inconclusive")

    def test_clock_offset_envelope_rejects_realtime_drift_over_one_millisecond(self):
        opening, closing, start, end = pair()
        for key in ("clock_before", "clock_after"):
            closing[key] = dict(closing[key], realtime_ns=closing[key]["realtime_ns"] + 2_000_000)
        result = ec.validate_pair(opening, closing, start, end, expected_rows=1000)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["reason"], "clock_offset_unstable")
        self.assertGreater(result["clock_mapping"]["offset_spread_ns"], 1_000_000)

    def test_sensitivity_is_assumption_only_and_respects_millisecond_delta(self):
        bounds = ec.sensitivity_bounds(15_000, 50_000_000, rows=1000)
        self.assertEqual(bounds["gross_gpu_energy_j"], 15.0)
        self.assertEqual(bounds["assumed_boundary_energy_upper_j"], 50.0)
        self.assertEqual(bounds["work_energy_lower_j"], 0.0)
        self.assertTrue(bounds["assumption_only"])
        self.assertNotIn("accuracy_bound", bounds)
        self.assertEqual(ec.sensitivity_bounds(15_000, float("nan"), rows=1000)["status"], "invalid_inputs")

    def test_process_inventory_is_an_explicit_admission_gate(self):
        clear = {"processes":{"status":"recorded","available":True,"rows":[{"pid":42,"used_gpu_memory_mib":10}]}}
        outside = {"processes":{"status":"recorded","available":True,"rows":[
            {"pid":42,"used_gpu_memory_mib":10},{"pid":7,"used_gpu_memory_mib":2}]}}
        missing = {"processes":{"status":"unavailable","available":False,"rows":[]}}
        self.assertEqual(ec.resource_process_admissible(clear, own_pid=42),
                         {"eligible":True,"status":"clear","external_processes":[]})
        self.assertFalse(ec.resource_process_admissible(outside, own_pid=42)["eligible"])
        self.assertFalse(ec.resource_process_admissible(missing, own_pid=42)["eligible"])

    def test_resource_snapshot_calls_handle_plus_output_pointer_abi(self):
        util_proto = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(ec.NvmlUtilization))
        memory_proto = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(ec.NvmlMemory))
        uint_proto = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_uint))
        selector_proto = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_uint, C.POINTER(C.c_uint))
        seen = []

        @util_proto
        def util(handle, out):
            seen.append(("util", handle))
            out.contents.gpu, out.contents.memory = 41, 12
            return 0

        @memory_proto
        def memory(handle, out):
            seen.append(("memory", handle))
            out.contents.total, out.contents.free, out.contents.used = 1000, 400, 600
            return 0

        @uint_proto
        def power(handle, out):
            seen.append(("power", handle))
            out.contents.value = 650000
            return 0

        @selector_proto
        def temperature(handle, selector, out):
            seen.append(("temperature", selector))
            out.contents.value = 71
            return 0

        @selector_proto
        def clock(handle, selector, out):
            seen.append(("clock", selector))
            out.contents.value = 1500
            return 0

        client = object.__new__(ec.NvmlEnergy)
        client.handle = C.c_void_p(1234)
        client.lib = SimpleNamespace(nvmlDeviceGetUtilizationRates=util,
            nvmlDeviceGetMemoryInfo=memory, nvmlDeviceGetPowerUsage=power,
            nvmlDeviceGetTemperature=temperature, nvmlDeviceGetClockInfo=clock)
        with mock.patch.object(ec.shutil, "which", return_value=None):
            snapshot = client.resource_snapshot()
        self.assertEqual(snapshot["fields"], {
            "gpu_utilization_percent":41,"memory_utilization_percent":12,
            "memory_total_bytes":1000,"memory_free_bytes":400,"memory_used_bytes":600,
            "power_watts":650.0,"temperature_c":71.0,"sm_clock_mhz":1500.0})
        self.assertEqual([name for name,_ in seen], ["util","memory","power","temperature","clock"])
        self.assertTrue(all(handle == 1234 for name,handle in seen[:3]))
        self.assertEqual(seen[3:], [("temperature",0),("clock",1)])

    def test_importing_module_does_not_initialize_nvml(self):
        with mock.patch.object(ec, "NvmlEnergy", side_effect=AssertionError("must not construct on import")):
            spec = importlib.util.spec_from_file_location("energy_counter_import_only", HERE / "energy_counter.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertEqual(module.ENERGY_FIELD_ID, 83)


if __name__ == "__main__":
    unittest.main()
