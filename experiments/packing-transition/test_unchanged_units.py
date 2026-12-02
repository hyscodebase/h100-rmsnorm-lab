"""CPU regressions for historical literals and byte units during row changes."""
import ast,json
from pathlib import Path
import unittest
import campaign,protocol,four_prerequisite
ROOT=Path(__file__).resolve().parents[2]
class UnchangedLiterals(unittest.TestCase):
    def test_byte_units_stay_binary_megabytes(self):
        self.assertEqual(campaign.MAX_ARCHIVE,64*(1<<20))
        self.assertEqual(campaign.MAX_MEMBER,16*(1<<20))
    def test_all_historical_registration_bytes_except_new_issue_are_unchanged(self):
        old=json.loads((ROOT/'experiments/packing-midpoint/plan.json').read_bytes())['registration']
        new=dict(protocol.load_plan()['registration']);old.pop('issue_url');new.pop('issue_url')
        self.assertEqual(new,old)
    def test_original_four_prerequisite_literals_are_unchanged(self):
        source=ast.parse((ROOT/'experiments/packing-midpoint/four_prerequisite.py').read_text())
        expected=next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED' for t in n.targets))
        self.assertEqual(four_prerequisite.EXPECTED,expected)
if __name__=='__main__':unittest.main()
