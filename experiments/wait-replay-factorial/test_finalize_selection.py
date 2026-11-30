"""Private CPU fixtures for standalone plan finalization; no GPU data files."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import finalize_selection as finalizer
from test_factorial import private_plan, synthetic_selection_fixture, selection_payloads


class FinalizerTests(unittest.TestCase):
    def test_derive_complete_or_all_fail_and_refuse_incomplete(self):
        plan,summary,primary=synthetic_selection_fixture(fail_r8_small=True)
        payloads=selection_payloads(plan,summary,primary)
        current=private_plan()
        derived=finalizer.derive_plan(current,"b"*40,payloads,"2026-12-01T00:00:00+00:00")
        self.assertEqual(derived["selection"]["selected_replays"],{"r1536-w4096":1,"r3328-w4096":8})
        self.assertEqual(len(derived["primary"]),32)
        self.assertTrue(derived["registered"])
        self.assertFalse(current["registered"])
        summary["timing_units"]=17
        with self.assertRaisesRegex(ValueError,"incomplete"):
            finalizer.derive_plan(current,"b"*40,selection_payloads(plan,summary,primary),"2026-12-01T00:00:00+00:00")
        plan,summary,primary=synthetic_selection_fixture(all_fail=True)
        self.assertIsNone(finalizer.derive_plan(current,"b"*40,selection_payloads(plan,summary,primary),"2026-12-01T00:00:00+00:00"))
        self.assertFalse(current["registered"])

    def test_default_dry_run_and_atomic_writer_in_private_directory(self):
        plan,summary,primary=synthetic_selection_fixture()
        payloads=selection_payloads(plan,summary,primary)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            path=root/"experiments/wait-replay-factorial/plan.json"
            path.parent.mkdir(parents=True)
            initial=(json.dumps(private_plan())+"\n").encode(); path.write_bytes(initial)
            with patch.object(finalizer,"ROOT",root),patch.object(finalizer,"verify_prior_report") as verify,patch.object(
                    finalizer,"reviewed_exports",return_value=payloads),contextlib.redirect_stdout(io.StringIO()) as output,contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(finalizer.main(["--reviewed-commit","b"*40]),0)
                self.assertTrue(json.loads(output.getvalue())["registered"])
                verify.assert_called_once_with(root)
            self.assertEqual(path.read_bytes(),initial)
            with patch.object(finalizer.os,"replace",wraps=finalizer.os.replace) as replace:
                finalizer.atomic_plan(path,b'{"private_atomic_test":true}\n')
                self.assertEqual(replace.call_count,1)
            self.assertEqual(path.read_bytes(),b'{"private_atomic_test":true}\n')
            self.assertEqual([item.name for item in path.parent.iterdir()],["plan.json"])

    def test_malformed_revision_refused_before_subprocess(self):
        with patch.object(finalizer,"verify_prior_report") as verify,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as failure:
                finalizer.main(["--reviewed-commit","not-a-commit"])
            self.assertEqual(failure.exception.code,2)
            verify.assert_not_called()


if __name__=="__main__": unittest.main()
