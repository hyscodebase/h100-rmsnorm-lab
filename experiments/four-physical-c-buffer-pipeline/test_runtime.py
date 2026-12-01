"""CPU-only runtime/topology tests. Fake clocks/graphs are not GPU evidence."""
import argparse
import ast
import builtins
import copy
from contextlib import contextmanager
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

import graph_metadata as gm
import protocol
import runtime as r


def conditions():
    return [dict(backend=backend, pool=pool,
                 samples=[dict(replay_count=8, cuda_event_seconds=0.2 + index * 0.01,
                               wall_seconds=(0.2 + index * 0.01) * 1.05) for _ in range(5)])
            for index, (backend, pool) in enumerate((b, p) for b in ("A", "B") for p in (1, 64, 1152))]


class RuntimeCPU(unittest.TestCase):
    def test_reset_eight_and_qualified_candidate_four_have_separate_codegen_gates(self):
        artifacts = {}
        q4 = types.SimpleNamespace(codegen=Mock(side_effect=AssertionError("Do not apply q4 candidate gate to reset8")))
        def kernel(warps):
            return types.SimpleNamespace(metadata=types.SimpleNamespace(num_warps=warps),n_regs=23,n_spills=0,
                                         asm={"ptx":"CPU-only synthetic PTX","cubin":b"CPU-only synthetic cubin"})
        reset = r._save_codegen(q4,kernel(8),"reset",artifacts)
        self.assertEqual(reset["num_warps"],8)
        metadata,_ = r._codegen(kernel(4))
        expected = dict(num_warps=4,n_regs=23,n_spills=0,artifact_sha256=metadata["artifact_sha256"])
        result = r._save_codegen(q4,kernel(4),"candidate",artifacts,candidate=True,expected_identity=expected)
        self.assertEqual(result["num_warps"],4)
        q4.codegen.assert_not_called()
        with self.assertRaisesRegex(RuntimeError,"reset kernel"):
            r._save_codegen(q4,kernel(4),"reset",{})
        changed = copy.deepcopy(expected); changed["n_regs"] = 24
        with self.assertRaisesRegex(RuntimeError,"identity/resources"):
            r._save_codegen(q4,kernel(4),"candidate",{},candidate=True,expected_identity=changed)
        with self.assertRaisesRegex(ValueError,"qualified four-warp"):
            r._save_codegen(q4,kernel(4),"candidate",{},candidate=True,expected_identity=None)

    def test_unprepared_capability_refuses_before_runtime_imports_or_locks(self):
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("torch", "triton", "reset_kernel"):
                raise AssertionError("Model/GPU module import before admission")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded), patch.object(r.gpu_lock, "assert_supervised_worker") as lock:
            with self.assertRaisesRegex(ValueError, "verified protocol capability"):
                r.run_prepared(protocol.load_plan(), None, argparse.Namespace(mode="pilot"), {}, {}, Mock())
            lock.assert_not_called()
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def test_worker_and_retained_lock_precede_helper_and_runtime_imports(self):
        for name in ("assert_supervised_worker", "assert_retained_for_runtime"):
            with self.subTest(name=name), patch.object(protocol, "require_prepared", return_value={}), \
                    patch.object(r.gpu_lock, "assert_supervised_worker"), patch.object(r.gpu_lock, "assert_retained_for_runtime"), \
                    patch.object(r.gpu_lock, name, side_effect=ValueError("CPU fixture lock refusal")), \
                    patch.object(protocol, "load_qualification_helpers") as helpers:
                with self.assertRaisesRegex(ValueError, "lock refusal"):
                    r.run_prepared(protocol.load_plan(), object(), argparse.Namespace(mode="pilot"), {}, {}, Mock())
                helpers.assert_not_called()

    def test_event_based_r8_calibration_uses_medians_and_wall_cap(self):
        rows = conditions()
        for row in rows:
            row["samples"][0]["cuda_event_seconds"] *= 0.5
            row["samples"][-1]["cuda_event_seconds"] *= 5
        result = r.derive_work(rows)
        self.assertEqual(result["replay_bursts_per_period"], 150)
        self.assertEqual(result["fastest_projected_cuda_event_seconds"], 30)
        self.assertAlmostEqual(result["slowest_projected_wall_seconds"], 39.375)
        self.assertEqual(len(result["condition_projections"]), 6)
        for sample in rows[-1]["samples"]:
            sample["wall_seconds"] = 1.0
        with self.assertRaisesRegex(ValueError, "90-second"):
            r.derive_work(rows)

    def test_bad_pilot_samples_and_duplicate_conditions_refuse(self):
        for value in (0, -1, float("nan"), float("inf"), True):
            rows = conditions()
            rows[0]["samples"][0]["cuda_event_seconds"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.derive_work(rows)
        rows = conditions()
        rows[-1] = copy.deepcopy(rows[0])
        with self.assertRaises(ValueError):
            r.derive_work(rows)

    def test_logical_work_has_r8_counts_and_large_python_integer_traffic(self):
        work = r.logical_work(3)
        self.assertEqual(work["graph_replays"], 24)
        self.assertEqual(work["norm_calls"], 24 * 1152)
        self.assertEqual(work["reset_calls"], work["norm_calls"])
        self.assertEqual(work["modeled_xr_bytes"], 24 * 1152 * 2048 * 4096 * 16)
        self.assertGreater(work["modeled_xr_bytes"], 2**32)
        self.assertLess(r.ELEMENTS, 2**31)
        with self.assertRaises(ValueError):
            r.logical_work(True)

    def test_reset_payload_is_integer_load_store_with_per_slot_bound(self):
        text = (Path(__file__).parent / "reset_kernel.py").read_text()
        tree = ast.parse(text)
        kernel = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_reset_bits")
        loads = [node for node in ast.walk(kernel) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load"]
        stores = [node for node in ast.walk(kernel) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "store"]
        self.assertEqual((len(loads), len(stores)), (2, 2))
        self.assertEqual([node.args[1].id for node in stores], ["x_bits", "r_bits"])
        self.assertNotIn("slot_offset", text)
        self.assertIn('"torch.int16"', text)
        self.assertIn("8388608", text)
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                             and node.func.attr in ("to", "cast") for node in ast.walk(kernel)))

    def test_comparison_failure_path_avoids_unbounded_nonzero_indices(self):
        tree = ast.parse(Path(r.__file__).read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_compare_tensor")
        source = ast.get_source_segment(Path(r.__file__).read_text(), function)
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertNotIn("nonzero", [node.func.attr for node in calls])
        self.assertIn("argmax", [node.func.attr for node in calls])
        self.assertIn("dtype=torch.int32", source)
        self.assertLess(r.ELEMENTS * (1 + 4), r.TEMP_LIMIT)

    def test_numerical_rejection_preserves_but_disqualifies_previous_periods(self):
        record = dict(periods=[{"CPU_FIXTURE_ONLY": True}], validation=dict(active_pool_outputs_bit_exact=True))
        save = Mock()
        r._reject(record, "synthetic_post_period", save)
        self.assertEqual(record["status"], "numerical_rejection")
        self.assertFalse(record["gate_passed"])
        self.assertFalse(record["validation"]["active_pool_outputs_bit_exact"])
        self.assertEqual(record["periods"], [])
        self.assertEqual(record["ineligible_period_observations"], [{"CPU_FIXTURE_ONLY": True}])
        save.assert_called_once()

    def test_nvml_existing_memory_values_epoch_and_valid_zero_are_preserved(self):
        sampler = r.NvmlSampler.__new__(r.NvmlSampler)
        sampler.handle = None
        def function(name, *types_):
            def fill(*args):
                value = args[-1]._obj
                if name == "nvmlDeviceGetMemoryInfo":
                    value.total, value.free, value.used = 100, 70, 30
                elif name == "nvmlDeviceGetUtilizationRates":
                    value.gpu, value.memory = 0, 0
                else:
                    value.value = 0
                return 0
            return fill
        sampler.fn = function
        with patch.object(r.time, "time", return_value=1234.5):
            row = sampler.read(1.0)
        self.assertEqual(row["status"], "valid")
        self.assertEqual(row["unix_time_seconds"], 1234.5)
        self.assertEqual((row["memory_total_bytes"], row["memory_free_bytes"], row["memory_used_bytes"]), (100, 70, 30))
        self.assertEqual(row["power_watts"], 0)


class GraphCPU(unittest.TestCase):
    def test_serial_chain_fingerprint_ignores_handle_enumeration_order(self):
        a = gm.validate_snapshot([10, 20, 30, 40], [0] * 4, [[10, 20], [20, 30], [30, 40]], expected_nodes=4)
        b = gm.validate_snapshot([4, 1, 3, 2], [0] * 4, [[1, 2], [2, 3], [3, 4]], expected_nodes=4)
        self.assertEqual(a["canonical_geometry_sha256"], b["canonical_geometry_sha256"])
        self.assertTrue(a["single_serial_chain"])

    def test_malformed_topologies_and_caps_fail(self):
        fixtures = [([1, 1, 3, 4], [0] * 4, [[1, 3], [3, 4], [4, 1]]),
                    ([1, 2, 3, 4], [0, 1, 0, 0], [[1, 2], [2, 3], [3, 4]]),
                    ([1, 2, 3, 4], [0] * 4, [[1, 2], [1, 3], [3, 4]]),
                    ([1, 2, 3, 4], [0] * 4, [[1, 2], [2, 1], [3, 4]]),
                    ([1, 2, 3, 4], [0] * 4, [[1, 2], [2, 3], [3, 99]])]
        for nodes, types_, edges in fixtures:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                gm.validate_snapshot(nodes, types_, edges, expected_nodes=4)
        with self.assertRaises(ValueError):
            gm.validate_snapshot(list(range(1, 10002)), [0] * 10001, [], expected_nodes=10001)

    def test_invalid_handle_never_opens_cuda_library(self):
        with patch.object(gm.ctypes, "CDLL", side_effect=AssertionError("Must not load libcudart")):
            for handle in (0, -1, True, "1"):
                with self.subTest(handle=handle), self.assertRaises(ValueError):
                    gm.graph_metadata(handle)


class StreamCPU(unittest.TestCase):
    def fake(self, failure_at=None):
        cuda = types.SimpleNamespace(current="default", constructors=[], event_streams=[])
        stream = types.SimpleNamespace(synchronize=lambda: None)
        @contextmanager
        def context(target):
            previous, cuda.current = cuda.current, target
            try:
                yield
            finally:
                cuda.current = previous
        class Event:
            def __init__(self, **kwargs):
                cuda.constructors.append(kwargs)
            def record(self, target):
                if cuda.current is not target:
                    raise AssertionError("Event and replay current stream differ")
                cuda.event_streams.append(target)
            def synchronize(self):
                pass
            def elapsed_time(self, other):
                return 100.0  # CPU fixture only, never a measured GPU value.
        cuda.stream, cuda.Event = context, Event
        calls = []
        class Graph:
            def replay(self):
                if cuda.current is not stream:
                    raise AssertionError("Graph replay escaped to default/current stream")
                calls.append(cuda.current)
                if len(calls) == failure_at:
                    raise RuntimeError("CPU fixture replay failure")
        return types.SimpleNamespace(cuda=cuda), stream, Graph(), calls

    def test_every_r8_replay_and_event_uses_declared_current_stream(self):
        torch, stream, graph, calls = self.fake()
        result = r._measure(torch, graph, stream, 3)
        self.assertEqual(len(calls), 24)
        self.assertEqual(result["graph_replays"], 24)
        self.assertTrue(all(value is stream for value in torch.cuda.event_streams))
        self.assertEqual(torch.cuda.current, "default")
        self.assertTrue(torch.cuda.constructors[1]["blocking"])

    def test_current_stream_restores_after_replay_exception(self):
        torch, stream, graph, calls = self.fake(failure_at=3)
        with self.assertRaisesRegex(RuntimeError, "CPU fixture replay failure"):
            r._measure(torch, graph, stream, 1)
        self.assertEqual(len(calls), 3)
        self.assertEqual(torch.cuda.current, "default")

    def test_nvml_classification_uses_successful_period_end_and_correlated_epoch(self):
        torch, stream, graph, _ = self.fake()
        sampler = Mock()
        sampler.finish.return_value = dict(status="unavailable", reason="CPU fixture")
        with patch.object(r, "NvmlSampler", return_value=sampler):
            result = r._measure(torch, graph, stream, 1, telemetry_uuid="CPU-FIXTURE")
        sampler.finish.assert_called_once_with(result["period_start_monotonic_seconds"], result["period_end_monotonic_seconds"])
        self.assertAlmostEqual(result["period_end_unix_time_seconds"] - result["period_start_unix_time_seconds"],
                               result["wall_seconds"], places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
