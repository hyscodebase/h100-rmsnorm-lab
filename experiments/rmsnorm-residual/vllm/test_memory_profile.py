import hashlib
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import memory_profile as profile


class CaptureReuseTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bytes = b"completed profile"
        self.sources = {"runner.py": "a" * 64}
        self.profiler = {"build": "35528883", "options": list(profile.PROFILE_OPTIONS)}
        for name, value in (("source_hashes", self.sources), ("profiler_identity", self.profiler),
                            ("adjudicate_collection", ([], [], [], {}))):
            self.enterContext(patch.object(profile, name, return_value=value))
        self.launch = self.enterContext(patch.object(profile.subprocess, "run", side_effect=self.capture))
        self.raw = self.enterContext(patch.object(profile.subprocess, "check_output", return_value="raw\n"))

    def capture(self, command, **kwargs):
        Path(command[command.index("--export") + 1]).write_bytes(self.bytes)
        return CompletedProcess(command, 0)

    def collect(self, seed=profile.NUMERIC_SEED, revision="1" * 40):
        qualification = {"seed": profile.NUMERIC_SEED, "gate_passed": True, "code_revision": revision,
                         "source_sha256": self.sources, "profiler": self.profiler}
        return profile.collect(seed, self.root, Path("ncu"), self.root, qualification, revision)

    def test_matching_capture_is_reused(self):
        first = self.collect()
        repeat = self.collect()
        self.assertEqual(first["profile_sha256"], hashlib.sha256(self.bytes).hexdigest())
        self.assertEqual(first["profile_sha256"], repeat["profile_sha256"])
        self.assertEqual(self.launch.call_count, 1)
        self.assertEqual(self.raw.call_count, 2)

    def test_changed_revision_seed_sources_or_tool_cannot_qualify(self):
        self.collect()
        for overrides in ({"revision": "2" * 40}, {"seed": profile.TIMING_SEEDS[0]}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.collect(**overrides)
        for values, changes in ((self.sources, {"runner.py": "b" * 64}), (self.profiler, {"build": "other"}),
                                (self.profiler, {"options": ["--different"]})):
            with self.subTest(changes=changes), patch.dict(values, changes), self.assertRaises(ValueError):
                self.collect()
        self.assertEqual(self.launch.call_count, 1)
        self.assertEqual(self.raw.call_count, 1)

    def test_legacy_capture_needs_its_own_provenance(self):
        old = self.root / "attempt-legacy"
        old.mkdir()
        (old / "capture.ncu-rep").write_bytes(self.bytes)
        with self.assertRaises(ValueError):
            self.collect()
        self.launch.assert_not_called()
        self.raw.assert_not_called()

    def test_modified_report_is_rejected_before_import(self):
        self.collect()
        next(self.root.glob("attempt-*/capture.ncu-rep")).write_bytes(b"replacement")
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual(self.raw.call_count, 1)

    def test_unsuccessful_process_cannot_leave_a_reusable_report(self):
        def failed(command, **kwargs):
            self.capture(command)
            return CompletedProcess(command, 1)

        self.launch.side_effect = failed
        with self.assertRaises(RuntimeError):
            self.collect()
        with self.assertRaises(ValueError):
            self.collect()
        self.raw.assert_not_called()
