"""CPU-only continuation rejection tests; no new GPU or native qualification."""
import copy,importlib.util,json,sys,unittest
from pathlib import Path
from unittest import mock
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import continuation_contract as cc

def spec():return json.loads((HERE/'plan.json').read_bytes())

class ContinuationCPU(unittest.TestCase):
    def test_preserved_baseline_and_cancelled_bytes_are_valid(self):
        self.assertEqual(cc.check(spec(),registered=False)['remaining_jobs'][0],['timing',64,8004])
    def test_false_registration_refuses(self):
        draft=spec();draft['registered']=False
        with self.assertRaisesRegex(ValueError,'Unregistered'):cc.check(draft)
    def test_complete_units_cannot_be_selected_again(self):
        bad=spec();bad['remaining_jobs'][0]=bad['original_closed_jobs'][0]
        with self.assertRaisesRegex(ValueError,'exact remaining order'):cc.check(bad,registered=False)
    def test_changed_cancellation_is_refused(self):
        def read(name):
            raw=cc.read(cc.ROOT,name)
            return raw+b' ' if name.endswith('cancelled-original/downloaded/record.json') else raw
        with self.assertRaisesRegex(ValueError,'Cancellation evidence changed'):cc.check(spec(),reader=read,registered=False)
    def test_recalibration_is_refused(self):
        bad=spec();bad['timing_pin_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'timing work changed'):cc.check(bad,registered=False)
    def test_new_failure_cannot_enable_automatic_retry(self):
        bad=spec();bad['allow_retry_of_new_failures']=True
        with self.assertRaisesRegex(ValueError,'Automatic retries'):cc.check(bad,registered=False)
    def test_only_administrative_paths_may_change(self):
        old=json.loads((cc.ROOT/'results/packing-midpoint/transport/timing/campaign-config.json').read_bytes());new=json.loads((HERE/'reviewed-config.json').read_bytes())
        cc.compare_configs(old,new,spec())
        for field in ('primary_prefix','pipeline_pin','timing_pin'):
            wrong=copy.deepcopy(new);wrong['remote'][field]+='-changed'
            with self.assertRaisesRegex(ValueError,'scientific inputs'):cc.compare_configs(old,wrong,spec())
        wrong=copy.deepcopy(new);wrong['remote']['output_dir']=old['remote']['output_dir']
        with self.assertRaisesRegex(ValueError,'Reused remote'):cc.compare_configs(old,wrong,spec())
    def test_offline_report_import_does_not_run_processes_or_gpu(self):
        loader=importlib.util.spec_from_file_location('continuation_offline_cpu_report',HERE/'report.py');module=importlib.util.module_from_spec(loader)
        with mock.patch('subprocess.run',side_effect=AssertionError('No process in offline import')),mock.patch('subprocess.Popen',side_effect=AssertionError('No process in offline import')):
            loader.loader.exec_module(module)
        self.assertEqual(str(module.RESULT),'results/packing-midpoint-continuation')

if __name__=='__main__':unittest.main()
