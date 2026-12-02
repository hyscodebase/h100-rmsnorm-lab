"""CPU-only tests for registered 2048-row preparation evidence."""
import json
from pathlib import Path
import sys
import tempfile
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


if __name__ == "__main__":
    unittest.main()
