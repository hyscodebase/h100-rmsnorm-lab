"""Unregistered helpers must refuse before configuration, SSH or Git mutations."""
from pathlib import Path
import copy
import runpy
import unittest
from unittest import mock
import protocol

ROOT=Path(__file__).resolve().parents[2]


class PreparationGuardCPU(unittest.TestCase):
    def check_helper(self,name):
        plan=copy.deepcopy(protocol.load_plan());plan['registered']=False
        with mock.patch.object(protocol,'load_plan',return_value=plan),mock.patch('subprocess.run') as run,mock.patch('subprocess.check_output') as output,mock.patch('subprocess.Popen') as child:
            with self.assertRaisesRegex(ValueError,'registered=false'):
                runpy.run_path(str(ROOT/'analysis/memory-query-policy-v2'/name))
            run.assert_not_called();output.assert_not_called();child.assert_not_called()

    def test_native_preflight_refuses_before_fetch_switch_or_ssh(self):self.check_helper('native_preflight.py')
    def test_gpu_prepare_refuses_before_fetch_switch_or_ssh(self):self.check_helper('gpu_prepare.py')


if __name__=='__main__':unittest.main()
