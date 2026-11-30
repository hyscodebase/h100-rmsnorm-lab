"""CPU regressions for replay work, qualification exercise and canonical bytes."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import campaign as c


def window(rows, replays, minimum):
    duration = minimum / 2
    bursts = [
        dict(start_s=0.01, end_s=duration, cuda_ms=duration * 1000),
        dict(start_s=duration + 0.01, end_s=minimum, cuda_ms=duration * 1000),
    ]
    graphs = 2 * 8 * replays
    return dict(start_s=0.0, end_s=minimum, wall_seconds=minimum,
                started_utc="2026-12-01T00:00:00+00:00",
                finished_utc="2026-12-01T00:00:24+00:00",
                bursts=bursts, attempted_graphs=graphs, completed_graphs=graphs,
                normalized_rows=graphs * 32 * rows, cuda_ms=minimum * 1000)


def fixture(rows, mode):
    replays = c.PLAN["replay_counts"][mode]
    blocks, windows = [], []
    for index in range(4):
        measured = window(rows, replays, 24)
        measured["warmup"] = window(rows, replays, 1)
        blocks.append(measured)
        for kind, source in (("warmup", measured["warmup"]), ("measured", measured)):
            traces = []
            for burst in source["bursts"]:
                start = round((burst["start_s"] + 0.0001) * 1e9)
                end = round((burst["end_s"] - 0.0001) * 1e9)
                names = ("call_start_ns", "body_start_ns", "after_begin_ns", "after_enqueue_ns",
                         "after_end_record_ns", "after_sync_ns", "after_elapsed_ns")
                trace = {name: start + offset for offset, name in enumerate(names)}
                trace.update(call_end_ns=end, cuda_ms=burst["cuda_ms"], repeats=replays,
                             thread_cpu_ns=1, process_cpu_ns=1, rusage={"voluntary_switches": 0})
                traces.append(trace)
            windows.append(dict(sequence=len(windows), kind=kind,
                                minimum_seconds=1 if kind == "warmup" else 24,
                                origin_perf_counter_s=0.0,
                                wall_seconds=source["wall_seconds"], cuda_ms=source["cuda_ms"],
                                normalized_rows=source["normalized_rows"], trace=traces))
    return dict(timing={"blocks": blocks}, diagnostics={"mode": "instrumented", "windows": windows},
                event_wait={"policy": "blocking", "end_event_requests": [
                    {"enable_timing": True, "blocking": True, "interprocess": False}]},
                replay_contract=c.expected_contract(mode, rows), qualification_replay_checks=[])


def qualified(rows, mode):
    result = fixture(rows, mode)
    result["timing"] = None
    result["diagnostics"]["windows"] = []
    checks = {name: {"synthetic": True} for name in (c.original.d.chain.REFERENCE, *c.original.d.chain.BACKENDS)}
    result["numerical"] = {"graph_checks": checks}
    result["qualification_replay_checks"] = [
        dict(backend=name, requested_replays=1, executed_replays=c.PLAN["replay_counts"][mode],
             streams=8, normalized_rows=result["replay_contract"]["normalized_rows_per_burst"],
             cuda_ms=1.0, post_graph_checks_sha256=c.original.ev.sha(c.original.ev.canonical(check)))
        for name, check in checks.items()
    ]
    return result


class ReplayCountTests(unittest.TestCase):
    def test_registered_latin_order_balances_each_shape(self):
        primary = [tuple(job) for job in c.PLAN["primary"]]
        self.assertEqual(len(primary), 18)
        self.assertEqual(len(set(primary)), 18)
        for shape_index, shape in enumerate(c.PLAN["shapes"]):
            positions = {mode: [] for mode in c.PLAN["modes"]}
            for seed_index, seed in enumerate(c.PLAN["timing_seeds"]):
                observed = [job[0] for job in primary
                            if list(job[1:3]) == shape and job[3] == seed]
                expected = [c.PLAN["modes"][(seed_index + shape_index + turn) % 3]
                            for turn in range(3)]
                self.assertEqual(observed, expected)
                for position, mode in enumerate(observed):
                    positions[mode].append(position)
            self.assertTrue(all(sorted(values) == [0, 1, 2] for values in positions.values()))
        offset = 0
        for seed_index, seed in enumerate(c.PLAN["timing_seeds"]):
            for round_index in range(3):
                order = list(range(len(c.PLAN["shapes"])))
                if (seed_index + round_index) % 2:
                    order.reverse()
                expected = [
                    (c.PLAN["modes"][(seed_index + shape_index + round_index) % 3],
                     *c.PLAN["shapes"][shape_index], seed)
                    for shape_index in order
                ]
                self.assertEqual(primary[offset:offset + 2], expected)
                offset += 2

    def test_period_work_and_wrong_group_rejection(self):
        from sustained_report import verify_window
        previous = c.original.d.chain.base.BURST_REPLAYS
        for mode, replays in c.PLAN["replay_counts"].items():
            with self.subTest(mode=mode):
                with c.contract.replay_count(replays, c.original.d.chain.base, c.counter_protocol):
                    verify_window(window(1536, replays, 24), 24, rows=1536)
                    wrong = 1 if replays == 32 else 32
                    with self.assertRaisesRegex(ValueError, "normalized row count"):
                        verify_window(window(1536, wrong, 24), 24, rows=1536)
                self.assertEqual(c.original.d.chain.base.BURST_REPLAYS, previous)
                self.assertEqual(c.counter_protocol.BURST_REPLAYS, previous)

    def test_scope_restores_after_exception(self):
        previous = c.original.d.chain.base.BURST_REPLAYS
        with self.assertRaisesRegex(RuntimeError, "probe"):
            with c.contract.replay_count(1, c.original.d.chain.base, c.counter_protocol):
                raise RuntimeError("probe")
        self.assertEqual(c.original.d.chain.base.BURST_REPLAYS, previous)
        self.assertEqual(c.counter_protocol.BURST_REPLAYS, previous)

    def test_trace_group_and_blocking_flags(self):
        for mode, replays in c.PLAN["replay_counts"].items():
            with self.subTest(mode=mode), c.contract.replay_count(
                    replays, c.original.d.chain.base, c.counter_protocol):
                result = fixture(1536, mode)
                c.verify_diagnostics(result, mode)
                c.verify_replay_contract(result, mode, 1536, 6301)
                result["diagnostics"]["windows"][1]["trace"][0]["repeats"] = 8 if replays != 8 else 32
                with self.assertRaisesRegex(ValueError, "Invalid burst"):
                    c.verify_diagnostics(result, mode)
                result = fixture(1536, mode)
                result["event_wait"]["end_event_requests"][0]["blocking"] = False
                with self.assertRaisesRegex(ValueError, "constructor flags"):
                    c.verify_diagnostics(result, mode)


class QualificationTests(unittest.TestCase):
    def test_blocking_constructor_for_every_group(self):
        path = Path(__file__).with_name("unit.py")
        spec = importlib.util.spec_from_file_location("replay_constructor_regression", path)
        unit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(unit)

        class Event:
            def __init__(self, **flags):
                self.flags = flags

        class Stream:
            pass

        torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event, Stream=Stream))
        works = [SimpleNamespace(stream=object()) for _ in range(8)]
        replay = unit.d.chain.base.Replay
        previous = (replay.__init__, replay.burst, unit.d.chain.base.collect_window)
        try:
            unit.configure_replay()
            for replays in (1, 8, 32):
                with unit.contract.replay_count(replays, unit.d.chain.base):
                    runner = replay(torch, works)
                    self.assertEqual(runner.end.flags, {
                        "enable_timing": True, "blocking": True, "interprocess": False})
                    self.assertEqual(runner.begin.flags, {"enable_timing": True})
                    self.assertEqual(len(runner.done), 8)
        finally:
            replay.__init__, replay.burst, unit.d.chain.base.collect_window = previous
        self.assertEqual(len(unit.END_EVENT_REQUESTS), 3)

    def test_qualification_probe_binds_group_and_output_checks(self):
        for mode in c.PLAN["modes"]:
            result = qualified(1536, mode)
            c.verify_replay_contract(result, mode, 1536, 6300)
            result["qualification_replay_checks"][0]["post_graph_checks_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Qualification replay exercise"):
                c.verify_replay_contract(result, mode, 1536, 6300)
            result = qualified(1536, mode)
            result["qualification_replay_checks"][0]["executed_replays"] = 0
            with self.assertRaisesRegex(ValueError, "Qualification replay exercise"):
                c.verify_replay_contract(result, mode, 1536, 6300)

    def test_selected_group_probe_is_executed(self):
        path = Path(__file__).with_name("unit.py")
        spec = importlib.util.spec_from_file_location("replay_unit_regression", path)
        unit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(unit)
        backends = (unit.d.chain.REFERENCE, *unit.d.chain.BACKENDS)
        graphs = {name: [object()] * 8 for name in backends}
        calls = []

        def burst(runner, graph, repeats):
            calls.append(repeats)
            return float(repeats)

        def graph_checks(torch, runner, mapping, works, norm_weight, weights):
            for graph in mapping.values():
                unit.diagnostic.ORIGINAL_BURST(runner, graph, 1)
            return [], {}

        runner = SimpleNamespace(streams=[object()] * 8)
        for replays in (1, 8, 32):
            unit.SELECTED_REPLAYS = replays
            unit.QUALIFICATION_REPLAY_CHECKS.clear()
            calls.clear()
            with patch.object(unit.diagnostic, "ORIGINAL_BURST", burst), patch.object(
                    unit, "ORIGINAL_VERIFY_OUTPUTS", graph_checks), unit.d.row_count(1536):
                unit.qualification_outputs(None, runner, graphs, None, None, None)
                self.assertIs(unit.diagnostic.ORIGINAL_BURST, burst)
            self.assertEqual(calls, [replays] * 3)
            self.assertEqual([p["backend"] for p in unit.QUALIFICATION_REPLAY_CHECKS], list(backends))
            self.assertTrue(all(p["requested_replays"] == 1 and p["executed_replays"] == replays
                                and p["normalized_rows"] == 8 * replays * 32 * 1536
                                for p in unit.QUALIFICATION_REPLAY_CHECKS))

    def test_canonical_qualification_bytes_use_normal_validator_path(self):
        mode = "r8"
        c.select_mode(mode)
        controls = {}
        campaign = "f" * 40
        template = {c.PLAN["instrumentation_path"]: c.PLAN["instrumentation_sha256"]}
        record = dict(mode=mode, campaign_revision=campaign,
                      controller_manifest_sha256=c.original.ev.sha(c.original.ev.canonical(controls)),
                      instrumentation_manifest_sha256=c.original.ev.sha(c.original.ev.canonical(template)),
                      status="measured", result=fixture(1536, mode))
        data = c.original.ev.canonical(qualified(1536, mode))
        with patch.object(c, "campaign_sources", return_value=(campaign, controls, "", {}, {})), patch.object(
                c, "OLD_VALIDATE") as core:
            c.validate(1536, 4096, 6301, record, data)
            self.assertIs(core.call_args.args[-1], data)
        self.assertEqual(c.original.d.chain.base.BURST_REPLAYS, 32)
        wrong = c.original.ev.canonical(qualified(1536, "r1"))
        with patch.object(c, "campaign_sources", return_value=(campaign, controls, "", {}, {})), patch.object(
                c, "OLD_VALIDATE"):
            with self.assertRaisesRegex(ValueError, "Replay work contract"):
                c.validate(1536, 4096, 6301, record, wrong)

    def test_source_gate_precedes_qualification_decode(self):
        c.select_mode("r8")
        campaign = "f" * 40
        template = {c.PLAN["instrumentation_path"]: c.PLAN["instrumentation_sha256"]}
        record = dict(mode="r8", campaign_revision=campaign,
                      controller_manifest_sha256=c.original.ev.sha(c.original.ev.canonical({})),
                      instrumentation_manifest_sha256=c.original.ev.sha(c.original.ev.canonical(template)))
        with patch.object(c, "campaign_sources", return_value=(campaign, {}, "", {}, {})), patch.object(
                c, "OLD_VALIDATE", side_effect=ValueError("source rejected")):
            with self.assertRaisesRegex(ValueError, "source rejected"):
                c.validate(1536, 4096, 6301, record, b"invalid JSON")
        self.assertEqual(c.original.d.chain.base.BURST_REPLAYS, 32)


if __name__ == "__main__":
    unittest.main()
