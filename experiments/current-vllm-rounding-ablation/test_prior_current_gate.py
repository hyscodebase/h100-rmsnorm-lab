"""Synthetic CPU-only validation for the prerequisite negative-closure gate."""

import copy
import json
import unittest

import contract as k


def negative_summary():
    plan = k.load_plan()
    return {
        "schema_version": 1,
        "study_id": "current-vllm-qualification-20261201",
        "dataset_state": "complete",
        "registered": True,
        "registered_units": 8,
        "observed_units": 8,
        "qualification_passed": False,
        "unit_outcomes": {"numerical_rejection": 8},
        "counts": {
            "first_pass_fixture_comparisons": 64,
            "matched_recheck_comparisons": 64,
            "paired_comparisons_including_rechecks": 128,
            "baseline_operator_invocations": 128,
            "candidate_operator_invocations": 128,
            "combined_norm_operator_invocations": 256,
        },
        "repeated_pass_agreement": {
            "paired_cases": 64,
            "all_pairs_identical": True,
            "matching_cases": {
                "mismatch_counts": 64,
                "first_differences": 64,
                "baseline_output_hashes": 64,
                "candidate_output_hashes": 64,
                "candidate_cubin_hashes": 64,
            },
        },
        "performance_collection": False,
        "source": {
            "qualification_revision": "1" * 40,
            "upstream_revision": k.UPSTREAM,
            "candidate_revision": plan["fixture_origins"]["revision"],
            "manifest_sha256": "2" * 64,
            "extension_sha256": "3" * 64,
        },
        "units": [
            {
                "rows": rows,
                "seed": seed,
                "status": "numerical_rejection",
                "gate_passed": False,
                "supervisor_closed": True,
                "supervisor_returncode": 2,
                "baseline_call_count": 16,
                "candidate_call_count": 16,
            }
            for rows in (256, 512, 1024, 2048)
            for seed in (6500, 6501)
        ],
    }


class PriorNegativeClosureGateTests(unittest.TestCase):
    def setUp(self):
        self.registration = {
            "prior_current_qualification_revision": "1" * 40,
        }
        self.summary = negative_summary()

    def test_complete_registered_negative_closure_passes(self):
        self.assertIs(k.validate_prior_current_closure(self.summary, self.registration), self.summary)

    def test_gate_rejects_incomplete_or_wrong_outcome(self):
        mutations = (
            lambda s: s.update(dataset_state="partial"),
            lambda s: s.update(registered=False),
            lambda s: s.update(observed_units=7),
            lambda s: s.update(qualification_passed=True),
            lambda s: s.update(unit_outcomes={"runtime_rejection": 8}),
            lambda s: s["counts"].update(candidate_operator_invocations=127),
            lambda s: s["repeated_pass_agreement"].update(all_pairs_identical=False),
            lambda s: s["source"].update(qualification_revision="9" * 40),
            lambda s: s["units"][0].update(supervisor_closed=False),
            lambda s: s["units"][0].update(supervisor_returncode=1),
            lambda s: s["units"][0].update(candidate_call_count=15),
            lambda s: s["units"][1].update(rows=s["units"][0]["rows"], seed=s["units"][0]["seed"]),
        )
        for mutate in mutations:
            summary = copy.deepcopy(self.summary)
            mutate(summary)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                k.validate_prior_current_closure(summary, self.registration)


class ActualPublishedClosure(unittest.TestCase):
    def test_actual_published_predecessor_schema_and_literal_bytes(self):
        plan = k.load_plan()
        registration = plan["registration"]
        name = registration["prior_current_summary_path"]
        data = (k.ROOT / name).read_bytes()
        self.assertEqual(k.sha(data), registration["prior_current_summary_sha256"])
        literal = k.git(k.ROOT, "cat-file", "blob",
                        registration["prior_current_publication_revision"] + ":" + name)
        self.assertEqual(data, literal)
        summary = json.loads(data)
        self.assertIs(k.validate_prior_current_closure(summary, registration), summary)


if __name__ == "__main__":
    unittest.main()
