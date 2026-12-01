"""CPU-only contract checks; no Torch, CUDA, SSH, or Git mutations."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("pipeline_protocol_under_test", HERE / "protocol.py")
k = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(k)


def base_record(mode, pool, seed):
    return dict(study_id=k.STUDY_ID, mode=mode, pool=pool, seed=seed,
                status="qualified" if mode == "pilot" else "measured", gate_passed=True,
                supervisor_closed=True, performance_collection=mode == "timing",
                validation=dict(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                                source_hashes_stable=True, source_pointers_stable=True,
                                graph_topology_valid=True))


class ProtocolTests(unittest.TestCase):
    def test_plan_is_fixed_and_false_registration_is_disabled(self):
        plan = k.load_plan()
        self.assertTrue(plan["registered"])
        k.require_registered(plan)
        plan = copy.deepcopy(plan)
        plan["registered"] = False
        self.assertFalse(plan["registered"])
        self.assertNotIn("pipeline_source_pin_sha256", plan["registration"])
        with self.assertRaisesRegex(ValueError, "registered=false"):
            k.require_registered(plan)
        changed = copy.deepcopy(plan)
        changed["operator"]["candidate_kernel_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen workload"):
            k.validate_plan(changed)

    def test_published_positive_rounding_grid_schema(self):
        plan = k.load_plan()
        summary = json.loads((k.ROOT / plan["registration"]["prior_ablation_summary_path"]).read_bytes())
        k.validate_positive_ablation_summary(summary, plan["registration"])
        broken = copy.deepcopy(summary)
        broken["counts"]["combined_norm_operator_invocations"] -= 1
        with self.assertRaisesRegex(ValueError, "complete registered positive closure"):
            k.validate_positive_ablation_summary(broken, plan["registration"])

    def test_pilot_record_exact_grid(self):
        plan = k.load_plan()
        record = base_record("pilot", None, 6600)
        record["periods"] = []
        record["pilot_conditions"] = [
            {"backend": backend, "pool": pool,
             "samples": [{"replay_count": 8, "wall_seconds": 1.0 + pool / 10000,
                          "cuda_event_seconds": 0.9 + pool / 10000} for _ in range(5)]}
            for backend in ("A", "B") for pool in plan["tensor"]["pool_sizes"]]
        k.validate_completed_record(plan, record, mode="pilot", pool=None, seed=6600)
        record["pilot_conditions"][0]["samples"].pop()
        with self.assertRaisesRegex(ValueError, "five valid one-R8-burst samples"):
            k.validate_completed_record(plan, record, mode="pilot", pool=None, seed=6600)
        record["pilot_conditions"][0]["samples"] = [
            {"replay_count": 8, "wall_seconds": 1.0, "cuda_event_seconds": float("nan")}
            for _ in range(5)]
        with self.assertRaisesRegex(ValueError, "one-R8-burst samples"):
            k.validate_completed_record(plan, record, mode="pilot", pool=None, seed=6600)

    def test_timing_record_fixed_replay_order_and_counts(self):
        plan = k.load_plan()
        bursts = 17
        record = base_record("timing", 64, 6602)
        record["telemetry"] = {"status": "recorded", "interval_seconds": 1,
                               "sample_count": 2, "coverage_complete": True,
                               "samples": [
                                   dict(status="valid", monotonic_seconds=i, scheduled_monotonic_seconds=i,
                                        query_end_monotonic_seconds=i + 0.01, utilization_percent=90,
                                        power_watts=600, memory_used_bytes=1_000_000, temperature_c=70)
                                   for i in (1.0, 2.0)]}
        backend_order = plan["timing"]["order_balance"]["6602"]["backend_order"]
        record["periods"] = [
            dict(index=i, backend=backend_order[i], replay_bursts=bursts,
                 graph_replays=bursts * 8, reset_calls=bursts * 8 * 1152, norm_calls=bursts * 8 * 1152,
                 wall_seconds=31.0, cuda_event_seconds=30.0,
                 validation={"active_pool_outputs_bit_exact": True})
            for i in range(4)]
        k.validate_completed_record(plan, record, mode="timing", pool=64, seed=6602,
                                    replay_bursts_per_period=bursts)
        record["telemetry"] = {"status": "unavailable", "reason": "mocked CPU-only test"}
        k.validate_completed_record(plan, record, mode="timing", pool=64, seed=6602,
                                    replay_bursts_per_period=bursts)
        record["periods"][1]["backend"] = "B"
        with self.assertRaisesRegex(ValueError, "fixed-work order"):
            k.validate_completed_record(plan, record, mode="timing", pool=64, seed=6602,
                                        replay_bursts_per_period=bursts)

    def test_numerical_rejection_is_terminal_negative_evidence(self):
        plan = k.load_plan()
        record = dict(study_id=k.STUDY_ID, mode="timing", pool=1152, seed=6601,
                      status="numerical_rejection", gate_passed=False, supervisor_closed=True,
                      rejection_stage="period_0_output_compare", periods=[])
        k.validate_completed_record(plan, record, mode="timing", pool=1152, seed=6601,
                                    replay_bursts_per_period=17)
        record.pop("rejection_stage")
        with self.assertRaisesRegex(ValueError, "named failure stage"):
            k.validate_completed_record(plan, record, mode="timing", pool=1152, seed=6601,
                                        replay_bursts_per_period=17)

    def test_timing_pin_requires_positive_closed_pilot(self):
        plan = k.load_plan()
        eligibility = "e" * 64

        def pilot_record():
            record = base_record("pilot", None, 6600)
            record.update(supervisor_returncode=0, periods=[],
                          public_proof={"eligibility_sha256": eligibility})
            record["pilot_conditions"] = [
                {"backend": backend, "pool": pool,
                 "samples": [{"replay_count": 8, "wall_seconds": 2.0,
                              "cuda_event_seconds": 1.0} for _ in range(5)]}
                for backend in ("A", "B") for pool in plan["tensor"]["pool_sizes"]]
            return record

        def pin_for(record, record_path, record_bytes):
            projections = [dict(backend=condition["backend"], pool=condition["pool"],
                                median_cuda_event_seconds=1.0, median_wall_seconds=2.0,
                                projected_cuda_event_seconds=30.0, projected_wall_seconds=60.0)
                          for condition in record["pilot_conditions"]]
            return dict(schema_version=1, study_id=k.STUDY_ID, state="frozen",
                        plan_sha256=k.sha(k.PLAN_PATH.read_bytes()), eligibility_sha256=eligibility,
                        pilot_seed=6600, pool_sizes=plan["tensor"]["pool_sizes"],
                        pilot_publication_revision="a" * 40, pilot_record_path=record_path,
                        pilot_record_sha256=k.sha(record_bytes), pilot_public_proof=record["public_proof"],
                        replay_bursts_per_period=30, fastest_projected_cuda_event_seconds=30.0,
                        slowest_projected_wall_seconds=60.0, condition_projections=projections)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            relative = Path("results/current-c-buffer-pipeline/pilot-s6600.json")
            destination = root / relative
            destination.parent.mkdir(parents=True)
            pilot = pilot_record()
            pilot_bytes = k.canonical(pilot) + b"\n"
            destination.write_bytes(pilot_bytes)
            pin_path = root / "TIMING_PIN.json"
            pin_path.write_bytes(k.canonical(pin_for(pilot, str(relative), pilot_bytes)))
            with mock.patch.object(k, "_git_blob", return_value=pilot_bytes):
                k.validate_timing_pin(plan, pin_path, eligibility_sha256=eligibility, root=root)

                negative_records = []
                rejected = pilot_record()
                rejected.update(status="numerical_rejection", gate_passed=False,
                                rejection_stage="pilot_exactness", supervisor_returncode=2)
                negative_records.append(rejected)
                bad_close = pilot_record()
                bad_close["supervisor_returncode"] = 2
                negative_records.append(bad_close)
                bad_gate = pilot_record()
                bad_gate.update(gate_passed=False, supervisor_returncode=2)
                negative_records.append(bad_gate)

                for record in negative_records:
                    raw = k.canonical(record) + b"\n"
                    destination.write_bytes(raw)
                    pin_path.write_bytes(k.canonical(pin_for(record, str(relative), raw)))
                    with self.subTest(status=record["status"], gate=record["gate_passed"],
                                      returncode=record["supervisor_returncode"]):
                        with self.assertRaises(ValueError):
                            k.validate_timing_pin(plan, pin_path, eligibility_sha256=eligibility, root=root)


if __name__ == "__main__":
    unittest.main()
