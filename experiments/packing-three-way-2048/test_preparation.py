"""CPU-only tests for registered 2048-row preparation evidence."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preparation


class RegisteredShapeTests(unittest.TestCase):
    def setUp(self):
        plan_path = ROOT / "experiments/packing-three-way-2048/design.json"
        self.plan = json.loads(plan_path.read_text())
        source_pin = self.plan["registration"]["three_way_source_pin"]
        if source_pin["publication_revision"] is None:
            # The shape tests stop before the later gate authenticates this ref.
            source_pin["publication_revision"] = "0" * 40

    def test_registered_plan_authenticates_selection_evidence_from_explicit_root(self):
        registration = preparation.validate_registered_shape(self.plan, root=ROOT)

        self.assertEqual(registration["selection_evidence"], self.plan["selection_evidence"])

    def test_missing_selection_evidence_root_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(preparation.PreparationError, "selection evidence file is missing"):
                preparation.validate_registered_shape(self.plan, root=Path(directory))

    def test_prepare_resolves_root_before_validating_registered_evidence(self):
        with patch.object(preparation, "require_source_pin_on_main",
                          side_effect=RuntimeError("reached source publication gate")) as gate:
            with self.assertRaisesRegex(RuntimeError, "reached source publication gate"):
                preparation.prepare(self.plan, args=object(), root=ROOT)

        gate.assert_called_once_with(
            ROOT,
            self.plan["registration"]["three_way_source_pin"]["publication_revision"],
        )

    def test_prepare_includes_registered_selection_in_public_proof(self):
        extension_bytes = b"CPU-only test extension"
        with tempfile.TemporaryDirectory() as directory:
            extension = Path(directory) / "test-extension.so"
            extension.write_bytes(extension_bytes)
            original_git_blob = preparation._git_blob

            def git_blob(root, revision, relative):
                if relative == "experiments/packing-three-way-2048/preparation.py":
                    return (Path(root) / relative).read_bytes()
                return original_git_blob(root, revision, relative)

            with (
                patch.object(preparation, "EXTENSION_SHA256", preparation.sha(extension_bytes)),
                patch.object(preparation, "require_source_pin_on_main"),
                patch.object(preparation, "_git_blob", side_effect=git_blob),
                patch.object(preparation, "validate_three_way_source_pin",
                             return_value={"pin_sha256": self.plan["registration"]["three_way_source_pin"]["sha256"]}),
                patch.object(preparation, "validate_qualification_package",
                             return_value={"codegen": {}}),
                patch.object(preparation, "validate_qualification_pair"),
                patch.object(preparation, "qualified_source_hashes", return_value={}),
            ):
                args = SimpleNamespace(mode="pilot", timing_pin=None, extension=extension)
                prepared = preparation.prepare(self.plan, args, root=ROOT)
                proof = preparation.require_prepared(prepared, self.plan)

        self.assertEqual(
            proof["selection_evidence_sha256"],
            self.plan["registration"]["selection_evidence"][0]["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
