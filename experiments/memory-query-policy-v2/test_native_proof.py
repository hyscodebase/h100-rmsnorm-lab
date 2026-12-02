"""Entirely fabricated CPU proof tapes; no native qualification or GPU evidence."""
import copy,hashlib,json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import native_proof as n
import protocol
import stream_contract as f

sha=lambda raw:hashlib.sha256(raw).hexdigest()


def fixture(root):
    old=copy.deepcopy(protocol.load_plan());old['registered']=True;old['gpu_runtime_implemented']=True
    old['CPU_ONLY_SYNTHETIC']=True
    old['sampler_diagnostic']['native_qualification_sha256']=None
    old['sampler_diagnostic']['native_qualification_publication_revision']=None
    plan_raw=(json.dumps(old,indent=2)+'\n').encode();controls=protocol.CONTROL_NAMES
    source={}
    for name in controls:
        raw=plan_raw if name==n.PLAN else (protocol.ROOT/name).read_bytes()
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw);source[name]=sha(raw)
    pin=dict(schema_version=1,study_id=old['study_id'],qualification_revision='a'*40,plan_sha256=sha(plan_raw),controller=source)
    pin_raw=(json.dumps(pin,indent=2)+'\n').encode();base=root/n.NATIVE;base.mkdir(parents=True)
    (base/'PIPELINE_PIN.json').write_bytes(pin_raw);(base/'REGISTERED_PLAN.json').write_bytes(plan_raw)
    artifacts={};methods=[]
    def add(name,raw):
        path=base/'artifacts'/name;path.parent.mkdir(exist_ok=True);path.write_bytes(raw)
        artifacts[name]=dict(sha256=sha(raw),path='/CPU_ONLY_NOT_EXECUTED/'+name)
        return dict(artifact=name,sha256=sha(raw),observed_file_bytes=len(raw),retained_bytes=len(raw),truncated=False)
    for backend in ('A','B'):
        method='independent_process';profile=old['sampler_diagnostic']['profiles'][backend]
        filename='sampler_entry.py'
        expected=dict(method=method,sample_profile=profile,source_sha256=source['experiments/memory-query-policy-v2/'+filename],
            pipeline_pin_sha256=sha(pin_raw),worker_pid=124,parent_pid=123)
        ready=dict(expected,kind='ready',schema_version=1,status='initialized',ready_monotonic_seconds=9.)
        frames=[ready]+[dict(kind='sample',index=i,sample=dict(status='valid',sample_profile=profile,memory_info_policy='sampled_each_query' if profile=='full_scalar' else 'omitted_by_design',memory_total_bytes=None,memory_free_bytes=None,function_statuses={f:0 for f in ('nvmlDeviceGetUtilizationRates','nvmlDeviceGetPowerUsage','nvmlDeviceGetTemperature')},monotonic_seconds=t,
            query_end_monotonic_seconds=t+.01,utilization_percent=100,power_watts=300,memory_used_bytes=123 if profile=='full_scalar' else None,temperature_c=42)) for i,t in enumerate((10.1,11.1,12.1))]
        frames.append(dict(kind='closed',sample_count=3,reason='requested_stop',finished_monotonic_seconds=13.1))
        raw=b''.join(f.encode(row) for row in frames);trace='trace.jsonl'
        receipt=dict(trace_sha256=sha(raw),stream_complete=True,thread_alive=False,error=None,returncode=0,forced_kill=False,child_waited=True,pid=124)
        observation=dict(expected_ready_identity=expected,lifecycle_receipt=receipt,period_start_monotonic_seconds=10.,
            period_end_monotonic_seconds=13.,raw_files={trace:add('CPU_'+backend+'_trace.jsonl',raw),'calls.jsonl':add('CPU_'+backend+'_calls.jsonl',b'')})
        methods.append(dict(backend=backend,method=method,profile=profile,ready=ready,observation=observation))
    probe_ready=dict(kind='ready',schema_version=1,status='initialized',worker_pid=125,parent_pid=123,
        method='independent_process',pipeline_pin_sha256=sha(pin_raw),
        source_sha256=source['experiments/memory-query-policy-v2/sampler_entry.py'],
        parent_guard=dict(linux_parent_death_signal=9),ready_monotonic_seconds=19.)
    probe_files={name:add('CPU_probe_'+name,raw) for name,raw in {
        'trace.jsonl':f.encode(probe_ready),'calls.jsonl':b'', 'stderr.log':b'',
        'OWNERSHIP.json':json.dumps(dict(pid=125,parent_pid=123,source_sha256=probe_ready['source_sha256'])).encode()}.items()}
    record=dict(study_id=old['study_id'],mode='sampler-native',status='sampler_qualified',gate_passed=True,
        native_sampler_qualified=True,gpu_work_started=False,supervisor_closed=True,supervisor_returncode=0,
        requested_gpu_uuid=old['registration']['required_gpu_uuid'],worker_pid=123,native_sampler_parent_pid=122,
        public_proof=dict(capability_scope='sampler_native',pipeline_pin_sha256=sha(pin_raw),plan_sha256=sha(n.canonical(old)),extension_sha256=old['operator']['extension_sha256']),
        native_sampler_source_controller=source,native_registration_plan_sha256=sha(n.canonical(old)),compiled_artifacts=artifacts,
        native_sampler_methods=methods,native_sampler_environment=dict(pointer_bytes=8,memory_struct_bytes=24,utilization_struct_bytes=8),
        native_parent_death_probe=dict(child_pid=125,worker_pid=123,child_before=dict(start_ticks=999),ready=probe_ready),
        native_parent_death_fixture=dict(qualified=True,worker_pid=123,child_pid=125,worker_returncode=-9,group_cleanup_before_observation=False,
            child_dead_observed=True,child_waited_by_supervisor=False,probe_stream_expected_unclosed=True,
            owner_kill_monotonic_seconds=20.,owner_waited_monotonic_seconds=20.01,observation_monotonic_seconds=20.02,
            child_before=dict(pid=125,state='S',parent_pid=123,process_group=123,start_ticks=999),child_after=None,raw_files=probe_files),
        CPU_ONLY_SYNTHETIC=True)
    current=copy.deepcopy(old);current['sampler_diagnostic']['native_qualification_publication_revision']='b'*40
    def write_record():
        raw=(json.dumps(record,indent=2)+'\n').encode();(base/'record.json').write_bytes(raw)
        current['sampler_diagnostic']['native_qualification_sha256']=sha(raw)
    write_record();return current,record,write_record


class NativeProofCPU(unittest.TestCase):
    def test_normalization_changes_only_two_publication_fields(self):
        plan=protocol.load_plan();changed=copy.deepcopy(plan);changed['sampler_diagnostic']['native_qualification_sha256']='a'*64
        self.assertEqual(n.normalized_plan(plan),n.normalized_plan(changed))
        changed['sampler_diagnostic']['minimum_paired_throughput_ratio_both_clocks_every_pair']=.5
        self.assertNotEqual(n.normalized_plan(plan),n.normalized_plan(changed))

    def test_unpublished_proof_refuses_before_evidence_reads(self):
        read=mock.Mock();plan=protocol.load_plan();plan['sampler_diagnostic']['native_qualification_sha256']=None;plan['sampler_diagnostic']['native_qualification_publication_revision']=None
        with self.assertRaisesRegex(ValueError,'published native qualification'):
            n.check(plan,Path('/CPU_ONLY_NOT_EXECUTED'),protocol.CONTROL_NAMES,read=read)
        read.assert_not_called()

    def test_complete_cpu_tape_rejects_control_or_criterion_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan,record,write=fixture(root)
            self.assertEqual(n.check(plan,root,protocol.CONTROL_NAMES)['publication_revision'],'b'*40)
            wrong=copy.deepcopy(plan);wrong['sampler_diagnostic']['A']='changed'
            with self.assertRaisesRegex(ValueError,'Only native-proof'):
                n.check(wrong,root,protocol.CONTROL_NAMES)
            path=root/'experiments/memory-query-policy-v2/nvml_reader.py';path.write_bytes(path.read_bytes()+b'\nCPU mutation')
            with self.assertRaisesRegex(ValueError,'Native-qualified control changed'):
                n.check(plan,root,protocol.CONTROL_NAMES)

    def test_killing_group_before_observation_cannot_prove_parent_death(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan,record,write=fixture(root);record['native_parent_death_fixture']['group_cleanup_before_observation']=True;write()
            with self.assertRaisesRegex(ValueError,'parent-only death observation'):
                n.check(plan,root,protocol.CONTROL_NAMES)

    def test_probe_ready_and_parent_guard_are_rederived_from_raw_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan,record,write=fixture(root)
            record['native_parent_death_probe']['ready']['parent_guard']['linux_parent_death_signal']=0;write()
            with self.assertRaisesRegex(ValueError,'retained READY/guard/source'):
                n.check(plan,root,protocol.CONTROL_NAMES)

    def test_changed_raw_trace_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan,record,write=fixture(root)
            (root/n.NATIVE/'artifacts/CPU_B_trace.jsonl').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'raw artifact changed'):
                n.check(plan,root,protocol.CONTROL_NAMES)

    def test_parent_traversal_and_symlink_evidence_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'real').write_bytes(b'CPU');(root/'link').symlink_to(root/'real')
            for name in ('../outside','link'):
                with self.assertRaises(ValueError):n.safe_read(root,name)


if __name__=='__main__':unittest.main()
