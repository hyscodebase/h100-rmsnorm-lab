"""CPU metadata-contract tests only; no new GPU execution is performed."""
import copy
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch
import repeat as r

class RepeatContract(unittest.TestCase):
    def setUp(self):
        path=next((r.ROOT/'results/four-two-packing-pipeline/collected/timing/records').glob('*.json'))
        self.parent=json.loads(path.read_bytes())
    def test_false_guard_precedes_git_and_missing_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);plan=json.loads((r.HERE/'plan.json').read_bytes());plan['registered']=False;(root/'plan.json').write_text(json.dumps(plan))
            with patch.object(r,'HERE',root),patch('subprocess.run',side_effect=AssertionError('No process before registration')):
                with self.assertRaisesRegex(ValueError,'registered=false'):
                    r.prepare(Path('/missing-config'),Path('/missing-pin'))
    def test_same_input_metadata_matches_while_clocks_may_change(self):
        actual=copy.deepcopy(self.parent);actual['periods'][0]['wall_seconds']*=1.5
        self.assertTrue(r.compare(self.parent,actual)['all_matched'])
    def test_source_input_reference_codegen_work_and_headroom_mutations_refused(self):
        mutations=(lambda d:d['immutable_source_hashes'].update(src_x='0'*64),
            lambda d:d['public_proof'].update(eligibility_sha256='0'*64),
            lambda d:d['periods'][0]['validation'].update(reference_output_sha256=['0'*64,'0'*64]),
            lambda d:d['compiled_codegen']['candidate'].update(n_regs=1),
            lambda d:d['periods'][0].update(norm_calls=1),
            lambda d:d['resources']['after_all_capture'].update(free_bytes=0),
            lambda d:d.update(supervisor_closed=False))
        for mutation in mutations:
            actual=copy.deepcopy(self.parent);mutation(actual)
            self.assertFalse(r.compare(self.parent,actual)['all_matched'])

if __name__=='__main__':unittest.main()
