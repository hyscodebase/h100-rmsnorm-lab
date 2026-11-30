"""Private synthetic completion receipts; no host queries or GPU evidence."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import inventory


class CompletionGateTests(unittest.TestCase):
    def fixture(self):
        return dict(state="complete", registered=True, timing_units=16,
                    registered_timing_units=16, qualification_units=4,
                    registered_qualification_units=4, complete_arm_sets=4,
                    registered_arm_sets=4, campaign_revision=inventory.NATIVE_CONTROLLER,
                    observation_profile="window_only", missing_units=[], failed_units=[])

    def test_complete_receipt(self):
        data = json.dumps(self.fixture()).encode()
        proof = inventory.verify_completion(data, inventory.sha(data), "a" * 40)
        self.assertEqual(proof["summary_sha256"], inventory.sha(data))

    def test_incomplete_or_wrong_receipt_runs_no_host_queries(self):
        changes = [("state", "collecting"), ("timing_units", 15),
                   ("timing_units", 16.0), ("registered", 1),
                   ("qualification_units", 3), ("complete_arm_sets", 3),
                   ("missing_units", ["missing"]), ("failed_units", ["failed"]),
                   ("campaign_revision", "b" * 40), ("observation_profile", "instrumented")]
        for key, value in changes:
            draft = copy.deepcopy(self.fixture()); draft[key] = value
            data = json.dumps(draft).encode()
            with self.subTest(key=key, value=value), patch.object(inventory, "command") as query:
                with self.assertRaises(ValueError):
                    inventory.collect(data, inventory.sha(data), "a" * 40, Path("/missing"))
                query.assert_not_called()

    def test_hash_and_commit_identity(self):
        data = json.dumps(self.fixture()).encode()
        for digest, commit in [("0" * 64, "a" * 40),
                               (inventory.sha(data), "main"),
                               (inventory.sha(data), "a" * 39)]:
            with self.subTest(digest=digest, commit=commit), self.assertRaises(ValueError):
                inventory.verify_completion(data, digest, commit)


if __name__ == "__main__":
    unittest.main()
