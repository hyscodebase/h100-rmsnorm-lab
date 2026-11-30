"""Regression checks for canonical qualification bytes and legacy evidence reuse."""
import copy
import json
import unittest

import campaign as c


class CampaignValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c.select_mode("spin")
        rejected = sorted((c.original.RAW / "rejected").glob("r1536-w4096-s6201-spin-*.json"))
        candidates = [c.original.read(path) for path in rejected]
        cls.record = next(record for record in candidates
                          if record["campaign_revision"] == c.LEGACY_CONTROLLER)
        cls.qualification = c.original.qualification_bytes(1536, 4096, 6201)
        if not isinstance(cls.qualification, bytes):
            raise AssertionError("Normal entry point must supply canonical bytes")

    def setUp(self):
        c.select_mode("spin")

    def test_saved_timing_accepts_canonical_qualification_bytes(self):
        record = copy.deepcopy(self.record)
        c.validate(1536, 4096, 6201, record, self.qualification)
        self.assertEqual(record, self.record)

    def test_tampered_qualification_policy_is_rejected(self):
        qualified = json.loads(self.qualification)
        qualified["event_wait"]["policy"] = "blocking"
        data = c.original.ev.canonical(qualified)
        record = copy.deepcopy(self.record)
        record["qualification_sha256"] = c.original.ev.sha(data)
        with self.assertRaisesRegex(ValueError, "another event policy"):
            c.validate(1536, 4096, 6201, record, data)

    def test_unregistered_controller_is_rejected(self):
        record = copy.deepcopy(self.record)
        record["campaign_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "Unregistered legacy controller"):
            c.validate(1536, 4096, 6201, record, self.qualification)

    def test_tampered_legacy_controller_digest_is_rejected(self):
        record = copy.deepcopy(self.record)
        record["controller_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "transport identity"):
            c.validate(1536, 4096, 6201, record, self.qualification)


if __name__ == "__main__":
    unittest.main()
