"""Fabricated CPU tapes for transport admission; never native/GPU evidence."""
import copy,hashlib,json,unittest
import sampler_metrics as m
import stream_contract as f
from test_sampler_metrics import fixture

def tape(backend='B',profile='full_scalar'):
    method='independent_process' if backend=='B' else 'same_process_thread'
    frames,_,receipt,_=fixture(method);worker,parent,child=122,121,123
    identity=dict(method=method,sample_profile=profile,source_sha256='a'*64,pipeline_pin_sha256='b'*64,worker_pid=child if backend=='B' else worker,parent_pid=worker if backend=='B' else parent)
    frames[0].update(identity)
    for frame in frames:
        if frame['kind']=='sample':
            frame['sample'].update(sample_profile=profile,memory_info_policy='sampled_each_query' if profile=='full_scalar' else 'omitted_by_design')
            if profile=='omit_memory_info':frame['sample'].update(memory_used_bytes=None,memory_total_bytes=None,memory_free_bytes=None)
    if backend=='B':frames[0]['parent_guard']=dict(pid=child,parent_pid=worker,linux_parent_death_signal=9,host_lock_fd=7)
    raw=b''.join(f.encode(row) for row in frames)
    receipt.update(trace_sha256=hashlib.sha256(raw).hexdigest(),pid=child,parent_pid=worker,method=method)
    observed=m.classify(raw,receipt,10.,13.,identity);observed.update(lifecycle_receipt=receipt,expected_ready_identity=identity,raw_files={})
    artifacts={}
    def add(name,data):
        artifact='CPU_ONLY_'+backend+'_'+name;artifacts[artifact]=data
        observed['raw_files'][name]=dict(artifact=artifact,sha256=hashlib.sha256(data).hexdigest(),retained_bytes=len(data),observed_file_bytes=len(data),truncated=False)
    if backend=='B':
        add('trace.jsonl',raw);add('calls.jsonl',b'')
        add('OWNERSHIP.json',json.dumps(dict(pid=child,parent_pid=worker,source_sha256='a'*64,pass_fds=[7])).encode())
        add('CHILD_RECEIPT.json',json.dumps({k:v for k,v in receipt.items() if k!='method'}).encode());add('PROCESS_RECEIPT.json',json.dumps(receipt).encode())
    else:
        add('snapshot-trace.jsonl',raw);add('snapshot-calls.jsonl',b'');add('THREAD_RECEIPT.json',json.dumps(receipt).encode())
    block=dict(telemetry=observed,period_start_monotonic_seconds=10.,period_end_monotonic_seconds=13.)
    record=dict(worker_pid=worker,sampler_parent_pid=worker,sampler_parent_parent_pid=parent)
    plan=dict(sampler_diagnostic=dict(A='same_process_thread',B='independent_process',profiles={'A':'full_scalar','B':profile}))
    controller={'experiments/memory-query-policy-v2/'+name:'a'*64 for name in ('thread_adapter.py','sampler_entry.py')}
    return block,record,plan,controller,artifacts

def check(items,backend='B'):
    block,record,plan,controller,artifacts=items
    return m.verify_observation(block,backend,record,plan,controller,'b'*64,artifacts)

class TransportedSamplerCPU(unittest.TestCase):
    def test_complete_both_method_tapes_rederive(self):
        for backend in 'AB':self.assertTrue(check(tape(backend),backend)['classification']['lifecycle_qualified'])
    def test_raw_trace_corruption_refuses_even_when_claimed_complete(self):
        items=tape();items[-1]['CPU_ONLY_B_trace.jsonl']+=b'changed'
        with self.assertRaisesRegex(ValueError,'bytes/size/hash'):check(items)
    def test_claimed_coverage_cannot_override_retained_classification(self):
        items=tape();items[0]['telemetry']['strict_operational_eligible']=False
        with self.assertRaisesRegex(ValueError,'raw classification'):check(items)
    def test_a_forged_parent_or_wrong_source_cannot_rebind_ready(self):
        for changed in ('worker_pid','sampler_parent_pid'):
            items=tape();items[1][changed]=999
            with self.assertRaisesRegex(ValueError,'ownership'):check(items)
        items=tape();items[3]['experiments/memory-query-policy-v2/sampler_entry.py']='c'*64
        with self.assertRaisesRegex(ValueError,'expected identity'):check(items)
    def test_missing_raw_ownership_cannot_be_hidden(self):
        items=tape();items[0]['telemetry']['raw_files'].pop('OWNERSHIP.json')
        with self.assertRaisesRegex(ValueError,'raw files missing'):check(items)

    def test_omission_tape_has_common_coverage_but_fails_original_full_requirement(self):
        derived=check(tape(profile='omit_memory_info'))['classification']
        self.assertTrue(derived['common_operational_eligible']);self.assertFalse(derived['strict_operational_eligible'])

    def test_raw_memory_call_cannot_hide_behind_omission_metadata(self):
        items=tape(profile='omit_memory_info');block,record,plan,controller,artifacts=items
        raw=json.dumps(dict(phase='start',function='nvmlDeviceGetMemoryInfo',start_monotonic_seconds=11.)).encode()+b'\n'
        name='CPU_ONLY_B_calls.jsonl';artifacts[name]=raw
        descriptor=block['telemetry']['raw_files']['calls.jsonl'];descriptor.update(sha256=hashlib.sha256(raw).hexdigest(),retained_bytes=len(raw),observed_file_bytes=len(raw))
        with self.assertRaisesRegex(ValueError,'raw log invoked'):check(items)

    def test_profile_in_plan_cannot_be_rebound_by_retained_ready(self):
        items=tape();items[2]['sampler_diagnostic']['profiles']['B']='omit_memory_info'
        with self.assertRaisesRegex(ValueError,'expected identity'):check(items)

if __name__=='__main__':unittest.main()
