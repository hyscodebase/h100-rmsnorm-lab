"""CPU design-corruption checks; not native, graph, numerical or GPU evidence."""
import copy
import unittest
import design


class DesignChecks(unittest.TestCase):
    def setUp(self):self.p=design.load()
    def test_complete_design_has_balanced_positions_and_transitions(self):
        self.assertIs(design.validate(self.p),self.p)
    def test_one_repeated_permutation_is_rejected(self):
        p=copy.deepcopy(self.p)
        p['timing']['orders']['8602']['backends_by_pool']['1']=p['timing']['orders']['8601']['backends_by_pool']['1']
        with self.assertRaisesRegex(ValueError,'permutations'):design.validate(p)
    def test_output_and_reference_must_remain_separate(self):
        p=copy.deepcopy(self.p);p['workload']['reference_output_group']='treatment'
        with self.assertRaisesRegex(ValueError,'Common-output'):design.validate(p)
    def test_swapped_source_identity_is_rejected(self):
        p=copy.deepcopy(self.p);p['backends']['four_physical']['num_warps']=2
        with self.assertRaisesRegex(ValueError,'Triton identity'):design.validate(p)
    def test_prospective_design_is_not_executable(self):
        p=copy.deepcopy(self.p);p['registered']=False;p['phase']='prospective_design_only'
        p.pop('registration',None)
        with self.assertRaisesRegex(ValueError,'Unregistered'):design.require_executable(p)

    def test_registration_requires_reviewed_evidence(self):
        p=copy.deepcopy(self.p);p['registered']=False;p['phase']='prospective_design_only'
        p.pop('registration',None)
        p['registered']=True;p['phase']='registered_runtime'
        with self.assertRaisesRegex(ValueError,'reviewed evidence'):design.require_executable(p)


if __name__=='__main__':unittest.main()
