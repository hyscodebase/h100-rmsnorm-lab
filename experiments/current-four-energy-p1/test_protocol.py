"""CPU-only registration and previous-result gate tests; no device access."""

import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("energy_protocol_tests", HERE / "protocol.py")
k = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(k)


def synthetic_pipeline_gate():
    reporter_path = "experiments/four-physical-c-buffer-pipeline/report.py"
    reporter_sha = "a" * 64
    source = {"pipeline_pin_sha256": "b" * 64, "qualification_revision": "c" * 40,
              "controller": {"experiments/four-physical-c-buffer-pipeline/runtime.py": "d" * 64}}
    rows = [dict(pool=1, seed=seed, complete=True, wall_ratio_B_over_A=1.0 + seed / 1e6,
                 cuda_ratio_B_over_A=1.0 + seed / 2e6) for seed in range(7101, 7107)]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    primary = stream.getvalue().encode()
    report = b"CPU-only synthetic prior report\n"
    inputs = {reporter_path: reporter_sha,
              "experiments/four-physical-c-buffer-pipeline/plan.json": "e" * 64}
    summary = dict(schema_version=1, study_id="four-physical-current-c-buffer-pipeline-20261201",
        dataset_state="complete", registered=True, registered_timing_units=18,
        successful_timing_units=18, registered_periods=72, observed_admitted_periods=72,
        timing_state="complete", source=source, inputs_sha256=inputs)
    summary_raw = k.canonical(summary) + b"\n"
    publication = "f" * 40
    registration = dict(prior_pipeline_publication_revision=publication, prior_pipeline_data_revision=publication,
        prior_pipeline_summary_sha256=k.sha(summary_raw), prior_pipeline_primary_sha256=k.sha(primary),
        prior_pipeline_report_sha256=k.sha(report), prior_pipeline_final_review_sha256=None,
        prior_pipeline_reporter_sha256=reporter_sha, prior_pipeline_reporter_path=reporter_path,
        prior_pipeline_pin_sha256=source["pipeline_pin_sha256"],
        prior_pipeline_controller_revision=source["qualification_revision"],
        prior_pipeline_controller_sha256=k.sha(k.canonical(source["controller"])),
        prior_pipeline_source_summary_sha256=k.sha(k.canonical(source)), prior_pipeline_p1_gate=None)
    review = dict(schema_version=1, study_id=summary["study_id"], data_revision=publication,
        summary_sha256=k.sha(summary_raw), primary_sha256=k.sha(primary), report_sha256=k.sha(report),
        inputs_sha256_sha256=k.sha(k.canonical(inputs)), review_kind="internal_model_review",
        reporter_sha256=reporter_sha,
        checks={"offline_report_reproduction":True,"all_input_hashes":True,"source_pins":True,
                "internal_independent_recompute":True,"relocated_without_git_or_lab":True},
        scope="Synthetic unit-test fixture only")
    review_raw = k.canonical(review) + b"\n"
    registration["prior_pipeline_final_review_sha256"] = k.sha(review_raw)
    return summary, summary_raw, primary, report, review, review_raw, registration


class ProtocolTests(unittest.TestCase):
    def test_draft_is_false_and_all_activation_metadata_stays_unbound(self):
        plan = k.load_plan()
        self.assertFalse(plan["registered"])
        self.assertEqual(len(k.CONTROL_NAMES), 10)
        self.assertNotIn("experiments/current-four-energy-p1/report.py", k.CONTROL_NAMES)
        self.assertNotIn("experiments/current-four-energy-p1/test_report.py", k.CONTROL_NAMES)
        for key, value in plan["registration"].items():
            if key.startswith("prior_pipeline_") and key not in (
                    "prior_pipeline_study_id", "prior_pipeline_summary_path", "prior_pipeline_primary_path",
                    "prior_pipeline_report_path", "prior_pipeline_final_review_path",
                    "prior_pipeline_reporter_path", "prior_pipeline_reporter_sha256",
                    "prior_pipeline_current_c_extension_sha256"):
                self.assertIsNone(value, key)
        with self.assertRaisesRegex(ValueError, "registered=false"):
            k.require_registered(plan)
        with self.assertRaisesRegex(ValueError, "registered=false"):
            k.verify_positive_prerequisite(plan)

    def test_plan_mutations_refuse_wrong_pool_grid_order_or_counter_semantics(self):
        plan = k.load_plan()
        for mutate in (
            lambda p: p["tensor"].update(pool_sizes=[1, 64]),
            lambda p: p["timing"]["heldout_seeds"].append(7307),
            lambda p: p["timing"]["order_balance"]["7301"].update(backend_order="BAAB"),
            lambda p: p["counter_semantics"].update(accuracy_bound="1mJ"),
            lambda p: p["registration"].update(candidate_num_warps=8),
        ):
            changed = copy.deepcopy(plan)
            mutate(changed)
            with self.subTest(change=mutate), self.assertRaises(ValueError):
                k.validate_plan(changed)

    def test_previous_pipeline_summary_helper_accepts_full_reviewed_six_seed_p1_gate(self):
        summary, summary_raw, primary, report, review, review_raw, reg = synthetic_pipeline_gate()
        # Match the synthetic primary rows exactly while retaining JSON string keys.
        parsed = list(csv.DictReader(io.StringIO(primary.decode())))
        reg["prior_pipeline_p1_gate"] = {
            row["seed"]: {"wall_ratio_B_over_A": float(row["wall_ratio_B_over_A"]),
                          "cuda_ratio_B_over_A": float(row["cuda_ratio_B_over_A"])}
            for row in parsed}
        result = k.validate_positive_pipeline_summary(summary, primary, report, review, reg,
            summary_bytes=summary_raw, final_review_bytes=review_raw)
        self.assertEqual(result["dataset_state"], "complete")
        self.assertEqual(set(result["p1_seed_ratios"]), set(range(7101, 7107)))
        wrong = copy.deepcopy(reg); wrong["prior_pipeline_p1_gate"]["7101"]["wall_ratio_B_over_A"] += 0.001
        with self.assertRaisesRegex(ValueError, "differs from primary"):
            k.validate_positive_pipeline_summary(summary, primary, report, review, wrong,
                summary_bytes=summary_raw, final_review_bytes=review_raw)

    def test_previous_pipeline_gate_rejects_subfloor_seed_even_when_rehashed(self):
        summary, summary_raw, primary, report, review, review_raw, reg = synthetic_pipeline_gate()
        rows = list(csv.DictReader(io.StringIO(primary.decode())))
        rows[2]["wall_ratio_B_over_A"] = "0.9949"
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
        bad_primary = stream.getvalue().encode()
        reg["prior_pipeline_primary_sha256"] = k.sha(bad_primary)
        review["primary_sha256"] = k.sha(bad_primary)
        review_raw = k.canonical(review) + b"\n"
        reg["prior_pipeline_final_review_sha256"] = k.sha(review_raw)
        with self.assertRaisesRegex(ValueError, "ratios >= 0.995"):
            k.validate_positive_pipeline_summary(summary, bad_primary, report, review, reg,
                summary_bytes=summary_raw, final_review_bytes=review_raw)

    def test_previous_pipeline_gate_binds_raw_bytes_review_checks_and_input_map(self):
        summary, summary_raw, primary, report, review, review_raw, reg = synthetic_pipeline_gate()
        with self.assertRaisesRegex(ValueError, "not a complete"):
            k.validate_positive_pipeline_summary(summary, primary, report, review, reg,
                summary_bytes=summary_raw + b" ", final_review_bytes=review_raw)
        broken = copy.deepcopy(review); broken["checks"]["all_input_hashes"] = False
        bad_raw = k.canonical(broken) + b"\n"; reg["prior_pipeline_final_review_sha256"] = k.sha(bad_raw)
        with self.assertRaisesRegex(ValueError, "not passed all offline/source/recompute checks"):
            k.validate_positive_pipeline_summary(summary, primary, report, broken, reg,
                summary_bytes=summary_raw, final_review_bytes=bad_raw)

    def test_energy_inconclusive_is_terminal_and_preserves_only_ordered_partial_periods(self):
        plan = k.load_plan()
        record = dict(study_id=k.STUDY_ID, mode="timing", pool=1, seed=7301,
            status="energy_inconclusive", gate_passed=False, supervisor_closed=True,
            energy_admitted=False, inconclusive_reason="synthetic field timestamp failure",
            periods=[dict(index=0, energy_admission={"status":"inconclusive"})])
        k.validate_completed_record(plan, record, mode="timing", pool=1, seed=7301,
                                    replay_bursts_per_period=78)
        record["periods"].append(dict(index=0, energy_admission={"status":"valid"}))
        with self.assertRaisesRegex(ValueError, "ordered completed-period evidence"):
            k.validate_completed_record(plan, record, mode="timing", pool=1, seed=7301,
                                        replay_bursts_per_period=78)


if __name__ == "__main__":
    unittest.main()
