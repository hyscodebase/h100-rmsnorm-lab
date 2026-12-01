"""CPU-only tests for the independent offline pipeline reporter.

Every record below is fabricated in memory. It is not a CUDA execution, a
qualification, a timing measurement, or publication evidence. No repository
scientific result is created or modified, and no Git/SSH/runtime is invoked.

Run with: python3 -B experiments/four-two-packing-pipeline/test_report.py
"""
import builtins
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent


def sha(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def load_report():
    """Import only offline source, with network/process/GPU entry blocked."""
    original_import = builtins.__import__

    def cpu_import(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "triton", "runtime", "reset_kernel"):
            raise AssertionError("CPU reporter test attempted a GPU/runtime import")
        return original_import(name, *args, **kwargs)

    spec = importlib.util.spec_from_file_location("pipeline_offline_report_under_test", HERE / "report.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous_path = list(sys.path)
    try:
        sys.path.insert(0, str(HERE))
        with mock.patch("builtins.__import__", side_effect=cpu_import), \
                mock.patch("subprocess.run", side_effect=AssertionError("No process execution in CPU report fixture")), \
                mock.patch("subprocess.Popen", side_effect=AssertionError("No process execution in CPU report fixture")):
            spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
    return module


report = load_report()


def plan_fixture():
    # Only the JSON workload is read. Its live registration is never executed.
    return json.loads((HERE / "plan.json").read_bytes())


def pilot_conditions():
    """Six synthetic R8 condition rows; outliers must not change the median."""
    result = []
    for index, (backend, pool) in enumerate((b, p) for b in ("A", "B") for p in (1, 64, 1152)):
        event = 0.2 + index * 0.01
        wall = event * 1.05
        samples = [dict(replay_count=8, cuda_event_seconds=event * factor,
                        wall_seconds=wall * factor) for factor in (0.5, 1.0, 1.0, 1.0, 4.0)]
        result.append(dict(backend=backend, pool=pool, samples=samples))
    return result


def validation_fixture(pool, source_hashes):
    return dict(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                source_hashes_stable=True, source_pointers_stable=True,
                source_hashes=copy.deepcopy(source_hashes),
                reference_output_sha256=[sha(b"synthetic reference x"), sha(b"synthetic reference residual")],
                comparison_temporary_peak_bytes=40 * (1 << 20),
                comparison_temporary_limit_bytes=64 * (1 << 20),
                element_comparisons=4 * pool * 2048 * 4096,
                backend_results={backend: dict(slots_checked=pool,
                                               normalized_output_mismatches=[0] * pool,
                                               updated_residual_mismatches=[0] * pool,
                                               first_differences=[])
                                 for backend in ("A", "B")})


def graph_fixture(offset=0):
    """A real-size but entirely synthetic serial topology, without CUDA."""
    nodes = [offset + index + 1 for index in range(2304)]
    geometry = dict(node_types=[0] * 2304, chain_edges=[[i, i + 1] for i in range(2303)])
    return dict(status="validated", raw_graph_handle=offset + 9999,
                library_loaded_by_helper=False, cudart_path="/synthetic/torch/lib/libcudart.so.12",
                runtime_version=12060, reported_node_count=2304, reported_edge_count=2303,
                node_type_query_statuses=[0] * 2304,
                api_calls=[dict(function=name, phase=phase, status=0)
                           for name, phase in (("cudaRuntimeGetVersion", "version"),
                                               ("cudaGraphGetNodes", "count"),
                                               ("cudaGraphGetNodes", "data"),
                                               ("cudaGraphGetEdges", "count"),
                                               ("cudaGraphGetEdges", "data"))],
                node_count=2304, edge_count=2303, kernel_node_count=2304,
                single_serial_chain=True, node_type_counts={"0": 2304},
                canonical_geometry_sha256=sha(canonical(geometry)), nodes=nodes,
                node_types=[0] * 2304, edges_by_node_index=geometry["chain_edges"])


def telemetry_fixture(start=1000.0, duration=32.0):
    samples = [dict(status="valid", monotonic_seconds=start + index,
                    scheduled_monotonic_seconds=start + index,
                    query_end_monotonic_seconds=start + index + 0.001,
                    unix_time_seconds=1_800_000_000 + start + index,
                    within_period=True, utilization_percent=90, memory_utilization_percent=75,
                    power_watts=400, memory_used_bytes=78 * (1 << 30),
                    memory_total_bytes=80 * (1 << 30), memory_free_bytes=2 * (1 << 30),
                    temperature_c=70) for index in range(int(duration) + 1)]
    return dict(status="recorded", interval_seconds=1, sample_count=len(samples),
                samples=samples, coverage_complete=True)


def period_fixture(pool, seed, index, backend, source_hashes, *, wall_gain=1.10, cuda_gain=1.10):
    bursts = 2
    wall = 36.0 / (wall_gain if backend == "B" else 1)
    event = 32.0 / (cuda_gain if backend == "B" else 1)
    begin = 1000.0 + index * 50
    calls = bursts * 8 * 1152
    rows = calls * 2048
    validation = validation_fixture(pool, source_hashes)
    return dict(index=index, backend=backend, pool=pool, replay_bursts=bursts,
                graph_replays=bursts * 8, reset_calls=calls, norm_calls=calls,
                normalized_rows=rows, modeled_xr_bytes=rows * 4096 * 16,
                wall_seconds=wall, cuda_event_seconds=event,
                calling_thread_cpu_ns=100_000_000, process_cpu_ns=150_000_000,
                cpu_scope="calling-thread loop including inter-burst bookkeeping; validation/capture/checkpoint excluded",
                period_start_monotonic_seconds=begin, period_end_monotonic_seconds=begin + wall,
                period_start_unix_time_seconds=1_800_000_000 + begin,
                period_end_unix_time_seconds=1_800_000_000 + begin + wall,
                clock_correlation=dict(monotonic_seconds=begin, unix_time_seconds=1_800_000_000 + begin),
                end_event_constructor_request=dict(enable_timing=True, blocking=True, interprocess=False),
                event_flag_observation="Python constructor invocation; no CUDA event-flags getter used",
                bursts=[dict(index=i, graph_replays=8, cuda_event_seconds=event / bursts,
                             start_monotonic_seconds=begin + i * wall / bursts,
                             end_monotonic_seconds=begin + (i + 1) * wall / bursts)
                        for i in range(bursts)],
                telemetry=telemetry_fixture(begin, wall),
                pre_validation=copy.deepcopy(validation), validation=validation)


def timing_record(plan, pool=1, seed=7701, *, wall_gain=1.10, cuda_gain=1.10):
    source_hashes = {name: sha(("synthetic " + name + " " + str(seed)).encode())
                     for name in ("src_x", "src_r", "weight")}
    order = plan["timing"]["order_balance"][str(seed)]["backend_order"]
    periods = [period_fixture(pool, seed, index, backend, source_hashes,
                              wall_gain=wall_gain, cuda_gain=cuda_gain)
               for index, backend in enumerate(order)]
    samples = [row for period in periods for row in period["telemetry"]["samples"]]
    record = dict(CPU_ONLY_SYNTHETIC_FIXTURE=True, study_id=plan["study_id"],
                  mode="timing", pool=pool, seed=seed, status="measured", gate_passed=True,
                  supervisor_closed=True, supervisor_returncode=0, performance_collection=True,
                  timing_admitted=True, periods=periods, pilot_conditions=[],
                  started_utc="2026-01-01T00:00:00+00:00", finished_utc="2026-01-01T00:05:00+00:00",
                  supervisor_closed_utc="2026-01-01T00:05:01+00:00",
                  validation=dict(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                                  source_hashes_stable=True, source_pointers_stable=True, graph_topology_valid=True),
                  immutable_source_hashes=source_hashes,
                  source_recipe=dict(seed=seed, method="CPU-only synthetic fixture", shared_between_implementations=True),
                  pool_bytes_both_implementations=72 * (1 << 30),
                  reset_qualification=dict(x_bit_mismatches=0, residual_bit_mismatches=0),
                  resources=dict(before_allocation=dict(free_bytes=82 * (1 << 30)),
                                 after_all_capture=dict(free_bytes=5 * (1 << 30)),
                                 after_complete=dict(free_bytes=5 * (1 << 30)),
                                 max_recorded_allocator_peak_bytes=74 * (1 << 30)),
                  graphs={backend + "-p" + str(pool): graph_fixture(10000 if backend == "B" else 0)
                          for backend in ("A", "B")},
                  telemetry=dict(status="recorded", interval_seconds=1, sample_count=len(samples),
                                 samples=samples, coverage_complete=True,
                                 periods=[period["telemetry"] for period in periods]))
    manifest = manifest_fixture()
    record["environment"] = dict(**manifest["gpu"], **manifest["software"])
    driver = dict(mapped_path="/synthetic/libcuda.so.550", resolved_path=manifest["runtime_driver_file"]["resolved_path"],
                  pathname_matches_maps_identity=True,
                  pathname_file_sha256=manifest["runtime_driver_file"]["sha256"],
                  size_bytes=manifest["runtime_driver_file"]["size_bytes"])
    record["runtime_library_maps"] = {stage: dict(status="recorded", libraries=[copy.deepcopy(driver)])
                                      for stage in ("after_environment_query", "after_extension_load", "after_complete")}
    record["compiled_codegen"], record["compiled_artifacts"] = {}, {}
    for label in ("reset", "candidate", "packing_four"):
        if label == "candidate":
            metadata = copy.deepcopy(plan["registration"]["qualified_candidate_codegen"])
            artifacts = metadata["artifact_sha256"]
            cubin = artifacts["cubin"]
        elif label == "packing_four":
            metadata = copy.deepcopy(plan["registration"]["packing_A"]["qualified_candidate_codegen"])
            artifacts = metadata["artifact_sha256"];cubin=artifacts["cubin"]
        else:
            cubin = sha(b"synthetic reset cubin metadata")
            artifacts = dict(cubin=cubin, ptx=sha(b"synthetic reset PTX metadata"))
            metadata = dict(artifact_sha256=artifacts, num_warps=8, n_regs=37, n_spills=0)
        record["compiled_codegen"][label] = metadata
        for kind, digest in artifacts.items():
            name = label + "-" + cubin + "-" + digest + "." + kind
            record["compiled_artifacts"][name] = dict(path="/synthetic/record-artifacts/" + name, sha256=digest)
    return record


def manifest_fixture():
    return dict(gpu=dict(uuid="GPU-CPU-ONLY-SYNTHETIC", name="CPU-only fabricated H100 label", driver="550.144.03"),
                software=dict(torch="2.14.0+cu126", torch_cuda="12.6", python="3.12.16", triton="3.7.0"),
                runtime_driver_file=dict(resolved_path="/synthetic/libcuda.so.550", sha256=sha(b"synthetic driver metadata"),
                                         size_bytes=123456))


def grid(plan, **kwargs):
    return {("timing", pool, seed): timing_record(plan, pool, seed, **kwargs)
            for pool in plan["tensor"]["pool_sizes"] for seed in plan["timing"]["heldout_seeds"]}


class ReportCPU(unittest.TestCase):
    def test_timing_pin_refuses_negative_or_unpassed_pilot_before_calibration(self):
        # Hash-consistent but fabricated predecessor records. The generic
        # closed-record schema permits a numerical rejection, so timing input
        # must explicitly demand a positively qualified pilot first.
        path = Path('results/four-two-packing-pipeline/CPU-ONLY-pilot.json')
        proof = {'CPU_ONLY_SYNTHETIC': True}
        for status,gate,code in (('numerical_rejection',False,0),('qualified',False,0),
                                 ('numerical_rejection',True,0),('qualified',True,2)):
            pilot = dict(status=status,gate_passed=gate,supervisor_closed=True,
                         supervisor_returncode=code,public_proof=proof)
            data = canonical(pilot)
            pin = dict(pilot_publication_revision='1'*40,pilot_record_path=str(path),
                       pilot_record_sha256=sha(data),pilot_public_proof=proof)
            reader = mock.Mock()
            reader.read.side_effect = lambda p: data if Path(p) == path else canonical(pin)
            reader.json.return_value = pin
            with self.subTest(status=status,gate=gate,code=code), \
                    mock.patch.object(report.k,'validate_completed_record') as generic, \
                    mock.patch.object(report,'calibration') as derive:
                with self.assertRaisesRegex(ValueError,'positively qualified'):
                    report.timing_input(reader,plan_fixture(),{'public_proof':proof})
                generic.assert_not_called()
                derive.assert_not_called()

    def test_pool_table_displays_partial_counts_observed_ranges_and_sensor_coverage(self):
        rows = [dict(pool=1,complete=True,wall_ratio_B_over_A=0.9,cuda_ratio_B_over_A=1.0,telemetry_complete=False),
                dict(pool=1,complete=True,wall_ratio_B_over_A=1.1,cuda_ratio_B_over_A=1.2,telemetry_complete=True),
                dict(pool=1,complete=False,wall_ratio_B_over_A=None,cuda_ratio_B_over_A=None,telemetry_complete=False)]
        text = report.pool_table(rows,[1,64,1152])
        self.assertIn('| 1 | 2/6 | 1.0000 [0.9000, 1.1000] | 1.1000 [1.0000, 1.2000] | 1/6 |',text)
        self.assertIn('| 64 | 0/6 | — | — | 0/6 |',text)
        self.assertIn('| 1152 | 0/6 | — | — | 0/6 |',text)

    def setUp(self):
        self.plan = plan_fixture()

    def test_strict_json_rejects_duplicate_keys_and_nonfinite_values(self):
        self.assertEqual(report.strict_json(b'{"count":0,"nested":{"ok":true}}'),
                         {"count": 0, "nested": {"ok": True}})
        for payload in (b'{"x":1,"x":2}', b'{"nested":{"x":1,"x":2}}',
                        b'{"x":NaN}', b'{"x":Infinity}', b'{"x":-Infinity}', b'{"x":1e999}'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                report.strict_json(payload)

    def test_calibration_uses_all_six_condition_medians_and_cuda_event_target(self):
        result = report.calibration(pilot_conditions())
        self.assertEqual(result["replay_bursts_per_period"], 150)
        self.assertEqual(len(result["condition_projections"]), 6)
        projections = {(row["backend"], row["pool"]): row for row in result["condition_projections"]}
        self.assertAlmostEqual(projections["A", 1]["median_cuda_event_seconds"], 0.2)
        self.assertAlmostEqual(projections["B", 1152]["projected_wall_seconds"], 39.375)
        self.assertGreaterEqual(min(row["projected_cuda_event_seconds"] for row in projections.values()), 30)

    def test_calibration_refuses_missing_duplicate_bad_counts_and_nonfinite_samples(self):
        for change in ("missing", "duplicate", "short", "wrong_replays", "zero", "negative", "nan", "infinity", "boolean"):
            conditions = pilot_conditions()
            if change == "missing":
                conditions.pop()
            elif change == "duplicate":
                conditions[-1] = copy.deepcopy(conditions[0])
            elif change == "short":
                conditions[0]["samples"].pop()
            elif change == "wrong_replays":
                conditions[0]["samples"][0]["replay_count"] = 1
            else:
                conditions[0]["samples"][0]["cuda_event_seconds"] = {
                    "zero": 0, "negative": -1, "nan": float("nan"),
                    "infinity": float("inf"), "boolean": True}[change]
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.calibration(conditions)

    def test_calibration_refuses_wall_cap_even_when_event_projection_passes(self):
        conditions = pilot_conditions()
        for sample in conditions[-1]["samples"]:
            sample["wall_seconds"] = 1.0
        with self.assertRaises(ValueError):
            report.calibration(conditions)

    def test_missing_units_remain_eighteen_explicit_incomplete_primary_rows(self):
        primary, periods, contrasts, recommendations = report.paired_rows(self.plan, {})
        self.assertEqual(len(primary), 18)
        self.assertTrue(all(row["complete"] is False for row in primary))
        self.assertTrue(all(row.get("wall_ratio_B_over_A") is None for row in primary))
        self.assertEqual(periods, [])
        self.assertEqual(len(recommendations), 3)
        self.assertTrue(all(row["eligible"] is False for row in recommendations))

    def test_complete_grid_keeps_all_seeds_and_both_throughput_metrics(self):
        primary, periods, contrasts, recommendations = report.paired_rows(self.plan, grid(self.plan))
        self.assertEqual(len(primary), 18)
        self.assertEqual(len(periods), 72)
        self.assertTrue(all(row["complete"] is True for row in primary))
        for row in primary:
            self.assertAlmostEqual(row["wall_ratio_B_over_A"], 1.10)
            self.assertAlmostEqual(row["cuda_ratio_B_over_A"], 1.10)
        self.assertEqual(len(recommendations), 3)
        self.assertTrue(all(row["eligible"] is True for row in recommendations))

    def test_each_metric_floor_must_pass_in_every_seed(self):
        for metric in ("wall_seconds", "cuda_event_seconds"):
            records = grid(self.plan)
            failed = records["timing", 64, 7706]
            for period in failed["periods"]:
                if period["backend"] == "B":
                    period[metric] = (36.0 if metric == "wall_seconds" else 32.0) / 1.04
            primary, _, _, recommendations = report.paired_rows(self.plan, records)
            affected = next(row for row in primary if row["pool"] == 64 and row["seed"] == 7706)
            self.assertTrue(affected["complete"])
            by_pool = {row["pool"]: row for row in recommendations}
            self.assertFalse(by_pool[64]["eligible"])
            self.assertTrue(by_pool[1]["eligible"])
            self.assertTrue(by_pool[1152]["eligible"])

    def test_missing_one_seed_blocks_only_its_pool_recommendation(self):
        records = grid(self.plan)
        del records["timing", 1152, 7704]
        primary, periods, _, recommendations = report.paired_rows(self.plan, records)
        self.assertEqual(sum(row["complete"] for row in primary), 17)
        self.assertEqual(len(periods), 68)
        self.assertFalse(next(row for row in recommendations if row["pool"] == 1152)["eligible"])

    def test_unavailable_telemetry_preserves_throughput_but_blocks_recommendation(self):
        records = grid(self.plan)
        records["timing", 1, 7702]["telemetry"] = dict(status="unavailable", reason="CPU-only missing telemetry fixture",
                                                       coverage_complete=False)
        primary, periods, _, recommendations = report.paired_rows(self.plan, records)
        row = next(row for row in primary if row["pool"] == 1 and row["seed"] == 7702)
        self.assertTrue(row["complete"])
        self.assertAlmostEqual(row["wall_ratio_B_over_A"], 1.10)
        self.assertEqual(len(periods), 72)
        self.assertFalse(next(row for row in recommendations if row["pool"] == 1)["eligible"])

    def test_rates_are_median_of_two_period_rates_not_pooled_time(self):
        record = timing_record(self.plan)
        a_index = 0
        for period in record["periods"]:
            if period["backend"] == "A":
                duration = (10.0, 30.0)[a_index]
                a_index += 1
            else:
                duration = 20.0
            period["wall_seconds"] = duration
            period["cuda_event_seconds"] = duration
        primary, _, _, _ = report.paired_rows(self.plan, {("timing", 1, 7701): record})
        row = next(row for row in primary if row["pool"] == 1 and row["seed"] == 7701)
        self.assertAlmostEqual(row["wall_ratio_B_over_A"], 0.75)
        self.assertAlmostEqual(row["cuda_ratio_B_over_A"], 0.75)

    def test_cross_pool_input_mismatch_preserves_raw_rates_and_disables_contrast(self):
        records = grid(self.plan)
        records["timing", 1152, 7703]["immutable_source_hashes"]["src_x"] = sha(b"different synthetic source")
        primary, _, contrasts, _ = report.paired_rows(self.plan, records)
        self.assertTrue(all(row["complete"] for row in primary))
        affected = [row for row in contrasts if row["seed"] == 7703]
        self.assertEqual(len(affected), 2)
        self.assertTrue(all(row["immutable_inputs_matched"] is False for row in affected))
        self.assertTrue(all(row["wall_ratio_pool1152_over_pool1"] is None
                            and row["cuda_ratio_pool1152_over_pool1"] is None for row in affected))
        self.assertTrue(all(row["immutable_inputs_matched"] for row in contrasts if row["seed"] != 7703))

    def test_negative_terminal_record_is_retained_but_never_primary_timing(self):
        record = timing_record(self.plan)
        record.update(status="numerical_rejection", gate_passed=False, rejection_stage="synthetic_post_period",
                      ineligible_period_observations=record["periods"], periods=[])
        primary, periods, _, recommendations = report.paired_rows(self.plan, {("timing", 1, 7701): record})
        self.assertEqual(sum(row["complete"] for row in primary), 0)
        self.assertEqual(periods, [])
        self.assertTrue(all(row["eligible"] is False for row in recommendations))
        self.assertEqual(len(record["ineligible_period_observations"]), 4)
        self.assertEqual(report.scientific_record(self.plan, record, manifest_fixture())["scientific_passed"], False)

    def test_successful_synthetic_metadata_is_audited_without_executing_gpu(self):
        audit = report.scientific_record(self.plan, timing_record(self.plan), manifest_fixture())
        self.assertIs(audit["scientific_passed"], True)
        self.assertIs(audit["telemetry_complete"], True)
        self.assertEqual(audit["exactness_observations"], 8)

    def test_candidate_identity_is_plan_derived_two_warps_separate_from_reset_eight(self):
        """Fabricated alternate metadata proves this is a plan-derived check."""
        plan = copy.deepcopy(self.plan)
        expected = copy.deepcopy(plan["registration"]["qualified_candidate_codegen"])
        self.assertEqual(expected["num_warps"], 2)
        expected["n_regs"] += 3
        expected["artifact_sha256"] = dict(cubin=sha(b"CPU-only alternate candidate cubin metadata"),
                                            ptx=sha(b"CPU-only alternate candidate PTX metadata"))
        plan["registration"]["qualified_candidate_codegen"] = expected
        record = timing_record(plan)
        self.assertEqual(record["compiled_codegen"]["candidate"], expected)
        self.assertEqual(record["compiled_codegen"]["reset"]["num_warps"], 8)
        self.assertTrue(report.scientific_record(plan, record, manifest_fixture())["scientific_passed"])
        for label, field, changed in (("candidate", "num_warps", 8), ("reset", "num_warps", 4),
                                      ("candidate", "n_regs", expected["n_regs"] + 1),
                                      ("candidate", "n_spills", expected["n_spills"] + 1)):
            tampered = copy.deepcopy(record)
            tampered["compiled_codegen"][label][field] = changed
            with self.subTest(label=label, field=field), self.assertRaises(ValueError):
                report.scientific_record(plan, tampered, manifest_fixture())

    def test_all_slot_exactness_checks_reject_flags_counts_hash_and_output_tampering(self):
        sources = {name: sha(name.encode()) for name in ("src_x", "src_r", "weight")}
        good = validation_fixture(64, sources)
        self.assertEqual(len(report.validation_observation(good, 64, sources)), 2)
        for change in ("one_mismatch", "missing_slot", "boolean_count", "false_flag", "source_hash",
                       "missing_backend", "first_difference", "oversize_temporary", "comparison_count", "reference_hash"):
            bad = copy.deepcopy(good)
            if change == "one_mismatch":
                bad["backend_results"]["B"]["normalized_output_mismatches"][-1] = 1
            elif change == "missing_slot":
                bad["backend_results"]["A"]["updated_residual_mismatches"].pop()
            elif change == "boolean_count":
                bad["backend_results"]["A"]["normalized_output_mismatches"][0] = False
            elif change == "false_flag":
                bad["reference_outputs_bit_exact"] = False
            elif change == "source_hash":
                bad["source_hashes"]["src_r"] = sha(b"tampered source")
            elif change == "missing_backend":
                del bad["backend_results"]["B"]
            elif change == "first_difference":
                bad["backend_results"]["A"]["first_differences"] = [{"slot": 0}]
            elif change == "oversize_temporary":
                bad["comparison_temporary_peak_bytes"] = 64 * (1 << 20) + 1
            elif change == "comparison_count":
                bad["element_comparisons"] -= 1
            else:
                bad["reference_output_sha256"][0] = "not-a-sha256"
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.validation_observation(bad, 64, sources)

    def test_scientific_audit_refuses_headroom_allocation_reset_driver_or_environment_tampering(self):
        for change in ("before_free", "after_free", "pool_bytes", "reset", "driver", "driver_guard", "stub", "environment"):
            record = timing_record(self.plan)
            if change == "before_free":
                record["resources"]["before_allocation"]["free_bytes"] = self.plan["telemetry"]["pre_allocation_minimum_free_bytes"] - 1
            elif change == "after_free":
                record["resources"]["after_all_capture"]["free_bytes"] = 4 * (1 << 30) - 1
            elif change == "pool_bytes":
                record["pool_bytes_both_implementations"] -= 1
            elif change == "reset":
                record["reset_qualification"]["residual_bit_mismatches"] = 1
            elif change in ("driver", "driver_guard", "stub"):
                driver = record["runtime_library_maps"]["after_extension_load"]["libraries"][0]
                if change == "driver":
                    driver["pathname_file_sha256"] = sha(b"wrong synthetic driver")
                elif change == "driver_guard":
                    driver["pathname_matches_maps_identity"] = False
                else:
                    driver["mapped_path"] = "/synthetic/stubs/libcuda.so"
            else:
                record["environment"]["torch_cuda"] = "12.9"
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.scientific_record(self.plan, record, manifest_fixture())

    def test_scientific_audit_reconstructs_topology_and_checks_artifact_metadata(self):
        for change in ("duplicate_node", "branch", "fingerprint", "node_query", "artifact_missing", "artifact_hash", "candidate_resource"):
            record = timing_record(self.plan)
            graph = record["graphs"]["B-p1"]
            if change == "duplicate_node":
                graph["nodes"][-1] = graph["nodes"][0]
            elif change == "branch":
                graph["edges_by_node_index"][-1] = [0, 2303]
            elif change == "fingerprint":
                graph["canonical_geometry_sha256"] = sha(b"wrong synthetic geometry")
            elif change == "node_query":
                graph["node_type_query_statuses"][100] = 1
            elif change == "artifact_missing":
                name = next(name for name in record["compiled_artifacts"] if name.startswith("candidate-") and name.endswith(".cubin"))
                del record["compiled_artifacts"][name]
            elif change == "artifact_hash":
                name = next(name for name in record["compiled_artifacts"] if name.startswith("reset-") and name.endswith(".ptx"))
                record["compiled_artifacts"][name]["sha256"] = sha(b"wrong synthetic retained artifact")
            else:
                record["compiled_codegen"]["candidate"]["n_regs"] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.scientific_record(self.plan, record, manifest_fixture())

    def test_scientific_audit_checks_actual_work_events_periods_and_fresh_reference(self):
        for change in ("zero_wall", "nan_event", "event_sum", "norm_rows", "modeled_bytes", "constructor", "cpu", "wall_bounds", "fresh_reference"):
            record = timing_record(self.plan)
            period = record["periods"][0]
            if change == "zero_wall":
                period["wall_seconds"] = 0
            elif change == "nan_event":
                period["cuda_event_seconds"] = float("nan")
            elif change == "event_sum":
                period["bursts"][0]["cuda_event_seconds"] += 1
            elif change == "norm_rows":
                period["normalized_rows"] -= 1
            elif change == "modeled_bytes":
                period["modeled_xr_bytes"] -= 1
            elif change == "constructor":
                period["end_event_constructor_request"]["blocking"] = False
            elif change == "cpu":
                period["calling_thread_cpu_ns"] = True
            elif change == "wall_bounds":
                period["period_end_monotonic_seconds"] += 1
            else:
                period["validation"]["reference_output_sha256"][0] = sha(b"changed synthetic reference")
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.scientific_record(self.plan, record, manifest_fixture())

    def test_telemetry_gaps_bad_resources_and_nonfinite_clocks_are_not_complete(self):
        good = telemetry_fixture(10.0, 3.0)
        self.assertTrue(report.telemetry_complete(good, 10.0, 13.0))
        for change in ("gap", "clock", "resource", "error", "count", "out_of_bounds"):
            bad = copy.deepcopy(good)
            if change == "gap":
                bad["samples"] = bad["samples"][::3]
                bad["sample_count"] = len(bad["samples"])
            elif change == "clock":
                bad["samples"][1]["monotonic_seconds"] = float("nan")
            elif change == "resource":
                bad["samples"][1]["utilization_percent"] = 101
            elif change == "error":
                bad["samples"][1]["status"] = "error"
            elif change == "count":
                bad["sample_count"] -= 1
            else:
                bad["samples"][0]["monotonic_seconds"] = 9.0
            with self.subTest(change=change):
                self.assertFalse(report.telemetry_complete(bad, 10.0, 13.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
