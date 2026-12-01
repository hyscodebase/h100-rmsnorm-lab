"""CPU-only fabricated predecessor fixtures; no scientific/native evidence."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import parent_evidence as parent

sha = lambda raw: hashlib.sha256(raw).hexdigest()


class ParentCPU(unittest.TestCase):
    def fixture(self, root):
        inventory = {}
        for index in range(18):
            name = f'results/packing-row-factorial/collected/timing/records/CPU_ONLY_{index}.json'
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'CPU_ONLY_NOT_GPU_EVIDENCE\n')
            inventory[name] = sha(path.read_bytes())
        summary = dict(study_id='paired-row-size-four-two-packing-20261201', dataset_state='complete',
            registered=True, successful_timing_units=18, observed_admitted_periods=144,
            source=dict(qualification_revision='b7dda0a29b48b1e7602bcfc56fae086af4f78165',
                pipeline_pin_sha256='2f46faf43bd5aef5c7621df023198b6e1517bb6d1f8e91f93825e2d7ae11eb25'),
            inputs_sha256=inventory, CPU_ONLY_SYNTHETIC=True)
        raw = json.dumps(summary).encode()
        (root / parent.PATH).write_bytes(raw)
        metadata = dict(path=parent.PATH, complete_required=True, sha256=sha(raw), publication_revision='a' * 40)
        return summary, metadata

    def test_false_registration_refuses_before_parent_reads_or_git(self):
        import protocol
        with mock.patch.object(parent, 'check') as read, mock.patch.object(protocol, '_git_blob') as git:
            with self.assertRaisesRegex(ValueError, 'registered=false'):
                protocol.verify_positive_prerequisite(dict(protocol.load_plan(), registered=False))
            read.assert_not_called(); git.assert_not_called()

    def test_outer_true_cannot_override_false_embedded_design(self):
        import protocol
        plan = protocol.load_plan(); plan['registered'] = True; plan['row_factorial']['registered'] = False
        with mock.patch('contract.load_plan', return_value=plan['row_factorial']):
            with self.assertRaisesRegex(ValueError, 'registered=false'):
                protocol.require_registered(plan)

    def test_closed_bytes_and_literal_publication_are_both_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _, metadata = self.fixture(root)
            result = parent.check(root, metadata, published=lambda revision, name: (root / name).read_bytes())
            self.assertEqual(result['closed_units'], 18)
            with self.assertRaisesRegex(ValueError, 'literal published'):
                parent.check(root, metadata, published=lambda *unused: b'changed')
            (root / parent.PATH).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'summary bytes'):
                parent.check(root, metadata)

    def test_collecting_wrong_source_or_partial_population_cannot_start_followup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); summary, metadata = self.fixture(root)
            for kind in ('collecting', 'source', 'records'):
                altered = copy.deepcopy(summary)
                if kind == 'collecting': altered['dataset_state'] = 'collecting'
                elif kind == 'source': altered['source']['qualification_revision'] = 'b' * 40
                else: altered['inputs_sha256'].pop(next(iter(altered['inputs_sha256'])))
                raw = json.dumps(altered).encode(); (root / parent.PATH).write_bytes(raw)
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    parent.check(root, dict(metadata, sha256=sha(raw)))

    def test_input_corruption_and_parent_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); summary, metadata = self.fixture(root)
            name = next(iter(summary['inputs_sha256']))
            (root / name).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'retained input'):
                parent.check(root, metadata)
            summary['inputs_sha256']['../outside'] = '0' * 64
            raw = json.dumps(summary).encode(); (root / parent.PATH).write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'Unsafe preceding'):
                parent.check(root, dict(metadata, sha256=sha(raw)), read=lambda name: raw if name == parent.PATH else b'CPU_ONLY_NOT_GPU_EVIDENCE\n')


if __name__ == '__main__':
    unittest.main()
