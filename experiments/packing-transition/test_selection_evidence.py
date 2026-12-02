"""CPU-only checks of closed retained bytes; no new GPU/native execution."""
from pathlib import Path
import unittest
import contract
import parent_evidence as p

ROOT=Path(__file__).resolve().parents[2]

class SelectionEvidence(unittest.TestCase):
    def metadata(self):return contract.load_plan()['registration']['completed_selection_evidence']
    def test_both_completed_inventory_bytes_are_authenticated(self):
        result=p.check_selection(ROOT,self.metadata(),published=lambda rev,name:(ROOT/name).read_bytes())
        self.assertEqual(len(result),2)
        self.assertTrue(all(r['closed_units']==18 and r['admitted_periods']==144 and r['retained_inputs']>0 for r in result))
    def test_missing_parent_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Both literal'):p.check_selection(ROOT,self.metadata()[:1])
    def test_literal_publication_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'literal publication'):
            p.check_selection(ROOT,self.metadata(),published=lambda *unused:b'changed')
    def test_retained_input_change_is_rejected(self):
        summaries={n for n,_ in p.SELECTION_PARENTS}
        with self.assertRaisesRegex(ValueError,'retained input'):
            p.check_selection(ROOT,self.metadata(),read=lambda name:(ROOT/name).read_bytes() if name in summaries else b'changed')

if __name__=='__main__':unittest.main()
