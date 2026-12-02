"""Audit existing four-packing files and deliberate CPU-only read mutations."""
from pathlib import Path
import unittest
from unittest.mock import patch
import four_prerequisite as f

ROOT=Path(__file__).resolve().parents[2]


class Reader:
    def __init__(self,changed=None):self.changed=changed;self.inventory={}
    def read(self,name):
        name=str(name);data=(ROOT/name).read_bytes();self.inventory[name]=True
        return data+b'\nCPU-only mutation' if name==self.changed else data


class FourPrerequisiteTests(unittest.TestCase):
    def test_offline_positive_files_without_process_or_gpu(self):
        reader=Reader()
        with patch('subprocess.run',side_effect=AssertionError('Offline audit cannot run a process')):
            result=f.four_evidence(ROOT,reader=reader,publication_check=False)
        self.assertEqual(result['proof']['codegen']['num_warps'],4)
        self.assertEqual(result['proof']['codegen']['n_regs'],56)
        self.assertIn('experiments/current-four-physical-qualification/candidate_kernel.py',reader.inventory)
        self.assertEqual(len(result['controller']),11)  # Original four-packing pin has11 files; two-packing has12.

    def test_changed_prerequisite_source_or_results_are_rejected(self):
        for name in ('experiments/four-physical-c-buffer-pipeline/protocol.py',
            'results/current-four-physical-qualification/summary.json',
            'results/current-four-physical-qualification/SOURCE_IDENTITY.json',
            'experiments/current-four-physical-qualification/contract.py',
            'experiments/current-four-physical-qualification/candidate_kernel.py'):
            with self.subTest(name=name),self.assertRaises((ValueError,KeyError)):
                f.four_evidence(ROOT,reader=Reader(name),publication_check=False)


if __name__=='__main__':unittest.main()
