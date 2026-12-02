"""CPU-only synthetic aggregation and draft refusal; no scientific result writes."""
import builtins,copy,importlib.util,json,sys,unittest
from pathlib import Path
from unittest import mock
HERE=Path(__file__).resolve().parent

def load_report():
    original=builtins.__import__
    def safe(name,*a,**kw):
        if name.split('.')[0] in ('torch','triton','runtime','reset_kernel'):raise AssertionError('No GPU import in offline reporter')
        return original(name,*a,**kw)
    spec=importlib.util.spec_from_file_location('sampler_offline_report_CPU',HERE/'report.py');module=importlib.util.module_from_spec(spec)
    with mock.patch('builtins.__import__',side_effect=safe),mock.patch('subprocess.run',side_effect=AssertionError('No subprocess')),mock.patch('subprocess.Popen',side_effect=AssertionError('No process')):spec.loader.exec_module(module)
    return module

r=load_report()

def records():
    result={}
    for seed in range(8101,8107):
        for pool in (1,64,1152):
            periods=[]
            for index,backend in enumerate('ABBA'):
                periods.append(dict(index=index,backend=backend,norm_calls=100,normalized_rows=204800,
                    wall_seconds=32.,cuda_event_seconds=32.,calling_thread_cpu_ns=1000,
                    telemetry=dict(strict_operational_eligible=False,common_operational_eligible=True,lifecycle_qualified=True)))
            result['timing',pool,seed]=dict(mode='timing',status='measured',periods=periods,
                telemetry=dict(periods=[p['telemetry'] for p in periods]),validation=dict(active_pool_outputs_bit_exact=True),
                resources=dict(after_all_capture=dict(free_bytes=5*(1<<30))),immutable_source_hashes={'CPU_ONLY':str(seed)})
    return result

class SamplerReportCPU(unittest.TestCase):
    def test_import_and_global_synthetic_operational_count(self):
        p=r.k.load_plan();primary,periods,_,decisions=r.paired_rows(p,records())
        self.assertEqual((len(primary),len(periods),len(decisions)),(18,72,1))
        self.assertEqual(decisions[0]['observed_omission_periods'],36);self.assertTrue(decisions[0]['eligible'])
    def test_single_bad_process_period_or_pair_blocks_global_claim(self):
        for kind in ('coverage','performance'):
            data=records();period=data['timing',64,8103]['periods'][1]
            if kind=='coverage':period['telemetry']['common_operational_eligible']=False
            else:period['wall_seconds']=period['cuda_event_seconds']=33.
            self.assertFalse(r.paired_rows(r.k.load_plan(),data)[3][0]['eligible'])
    def test_full_profile_coverage_is_descriptive_and_not_omission_adoption_guard(self):
        data=records()
        for record in data.values():
            for period in record['periods']:
                if period['backend']=='A':period['telemetry']['common_operational_eligible']=False
        self.assertTrue(r.paired_rows(r.k.load_plan(),data)[3][0]['eligible'])
    def test_missing_seed_pool_stays_pending(self):
        data=records();del data['timing',1,8106]
        self.assertFalse(r.paired_rows(r.k.load_plan(),data)[3][0]['eligible'])
    def test_false_draft_refuses_before_evidence_files(self):
        plan=r.k.load_plan();plan['registered']=False;reader=mock.Mock();reader.read.return_value=json.dumps(plan).encode()
        with self.assertRaisesRegex(ValueError,'registered=false'):r.source_inputs(reader)
        self.assertEqual(reader.read.call_count,1)

if __name__=='__main__':unittest.main()
