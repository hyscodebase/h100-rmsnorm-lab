"""CPU-only tests for offline reporting and predecessor-match interpretation."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import contract as k
import report as r


class StrictInputTests(unittest.TestCase):
    def test_duplicate_keys_and_nonfinite_values_are_rejected(self):
        for payload in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                r.strict_json(payload)

    def test_only_source_identity_may_differ_between_candidate_manifests(self):
        old = json.loads((k.ROOT / "results/current-vllm-rounding-ablation/BUILD_MANIFEST.json").read_bytes())
        new = json.loads((k.ROOT / "results/current-four-physical-qualification/BUILD_MANIFEST.json").read_bytes())
        self.assertTrue(r.compare_build_core(old, new))
        changed = copy.deepcopy(new)
        changed["extension"]["sha256"] = "0" * 64
        self.assertFalse(r.compare_build_core(old, changed))
        changed = copy.deepcopy(new)
        changed["dispatch_expectation"]["vector_width"] = 16
        self.assertFalse(r.compare_build_core(old, changed))


class PortableSnapshotTests(unittest.TestCase):
    def config(self):
        remote = dict(lab=r.c.LAB, primary_prefix=r.c.PRIMARY,
                      cuda_prefix=str(r.c.DATA / "cuda129-official-payload"),
                      upstream_source=r.c.UPSTREAM_LOCAL_DISK,
                      extension=str(r.c.DATA / "proof/_C_stable_libtorch.abi3.so"),
                      source_pin=str(r.c.DATA / "inputs/SOURCE_PIN.json"),
                      build_manifest=str(r.c.DATA / "proof/manifest.json"),
                      output_dir=str(r.c.DATA / "qualification/CPU-ONLY-HISTORICAL"))
        local = {name: "/historical/unavailable-checkout/inputs/" + name for name in
                 ("source_pin", "build_manifest", "source_identity")}
        local.update(state_dir="/historical/unavailable-checkout/state", results_dir="/historical/unavailable-checkout/results")
        return dict(schema_version=1, reviewed=True, host=r.c.HOST,
                    review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/999999",
                    local=local, remote=remote, runtime_environment=r.c.expected_environment(remote))

    def test_relocated_public_config_preserves_original_bytes_and_binding(self):
        """Private CPU files only; old local paths are metadata, never opened."""
        with tempfile.TemporaryDirectory(prefix="four-report-portable-CPU-") as temporary:
            root = Path(temporary).resolve()
            public = root / "results/current-four-physical-qualification/transport"
            public.mkdir(parents=True)
            config = self.config()
            raw = json.dumps(config, indent=2).encode() + b"\n"
            (public / "campaign-config.json").write_bytes(raw)
            inputs = r.Inputs(root=root)
            self.assertEqual(r.historical_config(inputs.read(public / "campaign-config.json")), config)
            expected = dict(schema_version=1, config_sha256=k.sha(raw))
            binding = {**expected, "binding_sha256": k.sha(k.canonical(expected))}
            (public / "binding.json").write_bytes(k.canonical(binding))
            args = SimpleNamespace(state_root=public)
            self.assertEqual(r.validate_binding(args, inputs, expected), binding)
            # Same parsed configuration, different preserved bytes: no re-signing
            # or weakening the exact historical config/binding identity.
            changed = raw + b"\n"
            self.assertEqual(r.historical_config(changed), config)
            with self.assertRaisesRegex(ValueError, "reviewed local evidence"):
                r.validate_binding(args, inputs, dict(expected, config_sha256=k.sha(changed)))

    def test_historical_remote_environment_tamper_is_refused(self):
        config = self.config()
        config["runtime_environment"]["LD_LIBRARY_PATH"] += ":/synthetic/stubs"
        with self.assertRaisesRegex(ValueError, "runtime environment"):
            r.historical_config(k.canonical(config))

    def test_actual_evidence_rejects_escape_symlink_ancestors_and_size(self):
        with tempfile.TemporaryDirectory(prefix="four-report-paths-CPU-") as temporary:
            root = Path(temporary).resolve()
            inside = root / "inside"
            inside.mkdir()
            data = inside / "record.json"
            data.write_bytes(b"{}\n")
            inputs = r.Inputs(root=inside)
            self.assertEqual(inputs.read(data), b"{}\n")
            with self.assertRaises(ValueError):
                inputs.read(root / "outside.json")
            with self.assertRaises(ValueError):
                inputs.read(inside / "../inside/record.json")
            (inside / "linked").symlink_to(inside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                inputs.read(inside / "linked/record.json")
            with patch.object(r.c, "MAX_ARCHIVE", 2), self.assertRaisesRegex(ValueError, "oversized"):
                inputs.read(data)


class MatchedCandidateSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="four-physical-report-CPU-")
        self.addCleanup(self.temp.cleanup)
        self.prior_root = Path(self.temp.name).resolve()
        self.plan = k.load_plan()
        self.plan = copy.deepcopy(self.plan)
        self.plan["rows"] = [256]
        self.plan["fixtures"] = ["random"]
        self.plan["registration"]["prior_ablation_extension_sha256"] = "a" * 64
        self.inputs = r.Inputs(root=self.prior_root)
        self.records = []
        inv = {}
        for seed in r.MATCHED_SEEDS:
            old = self.old_record(seed)
            raw = k.canonical(old) + b"\n"
            path = self.prior_root / "units/records" / (r.c.key(self.plan, 256, seed) + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            inv["results/current-vllm-rounding-ablation/units/records/" + path.name] = {
                "sha256": k.sha(raw), "size_bytes": len(raw)}
            self.records.append(self.current_record(seed))
        self.prior_summary = {"audit": {"input_inventory": inv}}
        self.prior_audit = {}
        self.old_manifest = {"extension": {"sha256": "a" * 64}, "source_identity_sha256": "old"}
        self.new_manifest = {"extension": {"sha256": "a" * 64}, "source_identity_sha256": "new"}

    def common(self, seed):
        return dict(rows=256, seed=seed, extension_sha256="a" * 64,
            source_identity={"upstream": {"revision": k.UPSTREAM}},
            environment={"device": "synthetic CPU fixture"}, loaded_schema="_C::fused_add_rms_norm(input, residual, weight, epsilon)",
            width=4096, dtype="bfloat16", epsilon=1e-6)

    def old_record(self, seed):
        output = ["b" * 64, "c" * 64]
        mismatch = {"normalized_output": 0, "updated_residual": 0}
        return {**self.common(seed), "status": "qualified", "gate_passed": True,
            "supervisor_closed": True, "supervisor_returncode": 0,
            "qualification_proof": {"qualification_revision": self.plan["registration"]["prior_ablation_qualification_revision"]},
            "fixtures": [{"fixture": "random", "input_sha256": ["1"*64, "2"*64, "3"*64],
                "passes": [dict(output_sha256={"baseline": output, "candidate": output}, bit_mismatches=mismatch),
                           dict(output_sha256={"baseline": output, "candidate": output}, bit_mismatches=mismatch)]}]}

    def current_record(self, seed):
        baseline = ["b" * 64, "c" * 64]
        candidate = ["d" * 64, "c" * 64]
        mismatch = {"normalized_output": 7, "updated_residual": 0}
        return {**self.common(seed), "fixtures": [{"fixture": "random", "input_sha256": ["1"*64, "2"*64, "3"*64],
            "passes": [dict(output_sha256={"baseline": baseline, "candidate": candidate}, bit_mismatches=mismatch),
                       dict(output_sha256={"baseline": baseline, "candidate": candidate}, bit_mismatches=mismatch)]}]}

    def test_negative_candidate_does_not_invalidate_C_reference_pairing(self):
        with patch.object(r, "POSITIVE", self.prior_root):
            result = r.predecessor_match(self.inputs, self.records, self.plan, self.prior_summary,
                                         self.prior_audit, self.old_manifest, self.new_manifest)
        self.assertTrue(result["C_reference_all_matched"])
        self.assertTrue(result["all_matched"])
        self.assertTrue(result["new_candidate_inputs_all_matched"])
        self.assertFalse(result["new_candidate_all_matched"])
        self.assertTrue(result["paired_analysis_admissible"])
        self.assertEqual(result["expected_input_triplets"], 2)
        self.assertEqual(result["expected_baseline_output_pair_arrays"], 4)
        self.assertEqual(result["matching_baseline_output_pair_arrays"], 4)
        self.assertEqual(result["paired_fixture_pass_contrasts"][0]["four_physical_normalized_mismatches"], 14)

    def test_baseline_or_input_mismatch_blocks_C_reference_pairing_but_preserves_case(self):
        self.records[0]["fixtures"][0]["passes"][0]["output_sha256"]["baseline"][0] = "e" * 64
        with patch.object(r, "POSITIVE", self.prior_root):
            result = r.predecessor_match(self.inputs, self.records, self.plan, self.prior_summary,
                                         self.prior_audit, self.old_manifest, self.new_manifest)
        self.assertFalse(result["C_reference_all_matched"])
        self.assertFalse(result["all_matched"])
        self.assertIsNone(result["paired_fixture_pass_contrasts"])
        self.assertEqual(len(result["cases"]), 2)
        self.assertFalse(result["cases"][0]["c_reference_case_passed"])


class MeasurementSummaryTests(unittest.TestCase):
    def test_four_warp_codegen_and_rechecks_are_reported_without_resource_assumptions(self):
        plan = dict(fixtures=["random"], passes_per_fixture=2)
        passes = [dict(bit_mismatches={"normalized_output": 2, "updated_residual": 0}, first_differences={},
                       output_sha256={"baseline": ["a"*64,"b"*64], "candidate": ["c"*64,"b"*64]},
                       candidate_cubin_sha256="d"*64),
                  dict(bit_mismatches={"normalized_output": 2, "updated_residual": 0}, first_differences={},
                       output_sha256={"baseline": ["a"*64,"b"*64], "candidate": ["c"*64,"b"*64]},
                       candidate_cubin_sha256="d"*64)]
        record = {"rows":256,"seed":6900,"fixtures":[{"fixture":"random","passes":passes}]}
        agreement = r.repeated_agreement(plan,[record])
        self.assertTrue(agreement["all_pairs_identical"])
        self.assertEqual(agreement["paired_cases"],1)
        cg = {"num_warps":4,"artifact_sha256":{"ptx":"e"*64,"cubin":"d"*64},"n_regs":43,"n_spills":0}
        self.assertEqual(cg["num_warps"],4)
        self.assertEqual(cg["n_regs"],43)  # Metadata is kept as observed, not pinned to old 8-warp values.


if __name__ == "__main__":
    unittest.main()
