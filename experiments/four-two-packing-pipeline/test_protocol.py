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


def synthetic_positive_fixture():
    """Fabricated CPU-only future closure; never published or GPU evidence."""
    plan = copy.deepcopy(k.load_plan());reg=plan["registration"]
    plan["registered"] = True
    reg.update(issue_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/999999",prior_ablation_publication_revision="a"*40,prior_ablation_review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/92",
        prior_qualification_report_sha256=k.sha(b"CPU-only synthetic reporter"),matched_predecessor_all_matched=True,
        qualified_candidate_codegen=dict(num_warps=2,n_regs=23,n_spills=0,artifact_sha256={"ptx":"b"*64,"cubin":"c"*64}))
    summary = json.loads((k.ROOT/"results/current-vllm-rounding-ablation/summary.json").read_bytes())
    pin=json.loads((k.ROOT/"results/current-two-physical-qualification/SOURCE_PIN.json").read_bytes())
    summary["study_id"]="current-vllm-two-physical-qualification-20261201"
    summary["source"].update(qualification_revision=reg["prior_ablation_qualification_revision"],
        candidate_revision=reg["prior_ablation_candidate_revision"],manifest_sha256=reg["prior_ablation_manifest_sha256"],
        extension_sha256=reg["prior_ablation_extension_sha256"],pin_sha256=reg["prior_ablation_source_pin_sha256"],
        source_identity_sha256=reg["prior_qualification_source_identity_sha256"],controller=pin["controller"],
        reporter_sha256=reg["prior_qualification_report_sha256"])
    for unit in summary["units"]:
        unit["seed"]={6700:7500,6701:7501}.get(unit["seed"],unit["seed"])
        unit.update(normalized_output_bit_mismatches=0,updated_residual_bit_mismatches=0)
    summary["totals"]={phase:dict(comparisons=128,passed=128,failed=0,normalized_output_bit_mismatches=0,
        updated_residual_bit_mismatches=0) for phase in ("first_pass","matched_recheck")}
    audit=dict(all_matched=True,C_reference_all_matched=True,new_candidate_all_matched=True,CPU_ONLY_SYNTHETIC=True)
    summary["matched_predecessor"]=audit
    summary["candidate_codegen_by_unit"]=[dict(rows=u["rows"],seed=u["seed"],**copy.deepcopy(reg["qualified_candidate_codegen"])) for u in summary["units"]]
    summary["candidate_binary_identities"]=["c"*64]
    reg["prior_ablation_summary_sha256"]=k.sha(k.canonical(summary))
    reg["matched_predecessor_sha256"]=k.sha(k.canonical(audit))
    return plan,summary,audit


class ProtocolTests(unittest.TestCase):
    def test_plan_is_fixed_and_false_registration_is_disabled(self):
        plan = k.load_plan()
        self.assertIsInstance(plan["registered"], bool)
        if plan["registered"]:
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

    def test_future_positive_four_warp_grid_is_mandatory(self):
        plan = copy.deepcopy(k.load_plan())
        plan["registered"] = False  # Independent negative fixture in either live state.
        with mock.patch.object(k, "_git_blob", side_effect=AssertionError("No Git before future closure")):
            with self.assertRaisesRegex(ValueError,"registered=false"):
                k.verify_positive_prerequisite(plan)
            changed = copy.deepcopy(plan); changed["registered"] = True
            changed["registration"]["issue_url"] = "https://github.com/hyscodebase/h100-rmsnorm-lab/issues/999999"
            changed["registration"]["prior_ablation_summary_sha256"] = None
            with self.assertRaisesRegex(ValueError,"incomplete"):
                k.verify_positive_prerequisite(changed)
        old = json.loads((k.ROOT / "results/current-vllm-rounding-ablation/summary.json").read_bytes())
        with self.assertRaisesRegex(ValueError,"positive closure"):
            k.validate_positive_ablation_summary(old,plan["registration"])

    def test_complete_synthetic_four_warp_positive_and_codegen_tampering(self):
        plan,summary,audit=synthetic_positive_fixture()
        k.require_registered(plan)
        k.validate_positive_ablation_summary(summary,plan["registration"])
        changes=(lambda x:x.update(qualification_passed=False),
                 lambda x:x["totals"]["matched_recheck"].update(updated_residual_bit_mismatches=1),
                 lambda x:x["source"].update(reporter_sha256="0"*64),
                 lambda x:x["candidate_codegen_by_unit"][0].update(num_warps=8),
                 lambda x:x["candidate_codegen_by_unit"][0].update(n_regs=24),
                 lambda x:x["candidate_codegen_by_unit"][1].update(rows=x["candidate_codegen_by_unit"][0]["rows"],seed=x["candidate_codegen_by_unit"][0]["seed"]),
                 lambda x:x["matched_predecessor"].update(new_candidate_all_matched=False))
        for change in changes:
            broken=copy.deepcopy(summary);change(broken)
            with self.subTest(change=change),self.assertRaises(ValueError):
                k.validate_positive_ablation_summary(broken,plan["registration"])

    def test_publication_report_bytes_are_checked_before_any_runtime_import(self):
        plan,summary,audit=synthetic_positive_fixture();reg=plan["registration"]
        payloads={reg["prior_ablation_summary_path"]:k.canonical(summary),reg["matched_predecessor_path"]:k.canonical(audit),
            reg["prior_qualification_report_path"]:b"CPU-only synthetic reporter"}
        for name in ("SOURCE_PIN.json","SOURCE_IDENTITY.json","BUILD_MANIFEST.json"):
            relative="results/current-two-physical-qualification/"+name
            payloads[relative]=(k.ROOT/relative).read_bytes()
        with tempfile.TemporaryDirectory(prefix="CPU-only-four-positive-") as temporary:
            root=Path(temporary)
            for name,data in payloads.items():
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            with mock.patch.object(k,"_git_blob",side_effect=lambda _root,_revision,name:payloads[name]):
                k.verify_positive_prerequisite(plan,root=root)
                (root/reg["prior_qualification_report_path"]).write_bytes(b"CPU-only tamper")
                with self.assertRaisesRegex(ValueError,"publication/local bytes differ: report"):
                    k.verify_positive_prerequisite(plan,root=root)

    def test_pilot_record_exact_grid(self):
        plan = k.load_plan()
        record = base_record("pilot", None, 7700)
        record["periods"] = []
        record["pilot_conditions"] = [
            {"backend": backend, "pool": pool,
             "samples": [{"replay_count": 8, "wall_seconds": 1.0 + pool / 10000,
                          "cuda_event_seconds": 0.9 + pool / 10000} for _ in range(5)]}
            for backend in ("A", "B") for pool in plan["tensor"]["pool_sizes"]]
        k.validate_completed_record(plan, record, mode="pilot", pool=None, seed=7700)
        record["pilot_conditions"][0]["samples"].pop()
        with self.assertRaisesRegex(ValueError, "five valid one-R8-burst samples"):
            k.validate_completed_record(plan, record, mode="pilot", pool=None, seed=7700)
        record["pilot_conditions"][0]["samples"] = [
            {"replay_count": 8, "wall_seconds": 1.0, "cuda_event_seconds": float("nan")}
            for _ in range(5)]
        with self.assertRaisesRegex(ValueError, "one-R8-burst samples"):
            k.validate_completed_record(plan, record, mode="pilot", pool=None, seed=7700)

    def test_timing_record_fixed_replay_order_and_counts(self):
        plan = k.load_plan()
        bursts = 17
        record = base_record("timing", 64, 7702)
        record["telemetry"] = {"status": "recorded", "interval_seconds": 1,
                               "sample_count": 2, "coverage_complete": True,
                               "samples": [
                                   dict(status="valid", monotonic_seconds=i, scheduled_monotonic_seconds=i,
                                        query_end_monotonic_seconds=i + 0.01, utilization_percent=90,
                                        power_watts=600, memory_used_bytes=1_000_000, temperature_c=70)
                                   for i in (1.0, 2.0)]}
        backend_order = plan["timing"]["order_balance"]["7702"]["backend_order"]
        record["periods"] = [
            dict(index=i, backend=backend_order[i], replay_bursts=bursts,
                 graph_replays=bursts * 8, reset_calls=bursts * 8 * 1152, norm_calls=bursts * 8 * 1152,
                 wall_seconds=31.0, cuda_event_seconds=30.0,
                 validation={"active_pool_outputs_bit_exact": True})
            for i in range(4)]
        k.validate_completed_record(plan, record, mode="timing", pool=64, seed=7702,
                                    replay_bursts_per_period=bursts)
        record["telemetry"] = {"status": "unavailable", "reason": "mocked CPU-only test"}
        k.validate_completed_record(plan, record, mode="timing", pool=64, seed=7702,
                                    replay_bursts_per_period=bursts)
        record["periods"][1]["backend"] = "B"
        with self.assertRaisesRegex(ValueError, "fixed-work order"):
            k.validate_completed_record(plan, record, mode="timing", pool=64, seed=7702,
                                        replay_bursts_per_period=bursts)

    def test_numerical_rejection_is_terminal_negative_evidence(self):
        plan = k.load_plan()
        record = dict(study_id=k.STUDY_ID, mode="timing", pool=1152, seed=7701,
                      status="numerical_rejection", gate_passed=False, supervisor_closed=True,
                      rejection_stage="period_0_output_compare", periods=[])
        k.validate_completed_record(plan, record, mode="timing", pool=1152, seed=7701,
                                    replay_bursts_per_period=17)
        record.pop("rejection_stage")
        with self.assertRaisesRegex(ValueError, "named failure stage"):
            k.validate_completed_record(plan, record, mode="timing", pool=1152, seed=7701,
                                        replay_bursts_per_period=17)

    def test_timing_pin_requires_positive_closed_pilot(self):
        plan = k.load_plan()
        eligibility = "e" * 64

        def pilot_record():
            record = base_record("pilot", None, 7700)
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
                        pilot_seed=7700, pool_sizes=plan["tensor"]["pool_sizes"],
                        pilot_publication_revision="a" * 40, pilot_record_path=record_path,
                        pilot_record_sha256=k.sha(record_bytes), pilot_public_proof=record["public_proof"],
                        replay_bursts_per_period=30, fastest_projected_cuda_event_seconds=30.0,
                        slowest_projected_wall_seconds=60.0, condition_projections=projections)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            relative = Path("results/four-two-packing-pipeline/pilot-s7700.json")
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
