"""Explicit synthetic CPU evidence; never executes NVML, CUDA or Torch."""
import base64
import copy
import json
from pathlib import Path
import unittest
from unittest import mock

import protocol as k
import cuda_child as child
import nvml_observer as nv


def xml(rows):
    table = ''.join('<process_info><pid>%d</pid><type>%s</type><process_name>%s</process_name>'
        '<used_memory>%d MiB</used_memory></process_info>' %
        (r['pid'], r['type'], r['process_name'], r['used_gpu_memory_bytes']//k.MiB) for r in rows)
    return '<nvidia_smi_log><driver_version>'+k.GPU_DRIVER+'</driver_version><gpu><uuid>'+k.GPU_UUID+'</uuid><processes>'+table+'</processes></gpu></nvidia_smi_log>'


from nvml_process import synthetic_inventory as native_inventory

def sample(stamp, rows=()):
    rows = list(rows)
    value=dict(status='valid',perf_counter_ns=stamp,query_start_ns=stamp,query_end_ns=stamp+100,
        gpu_uuid=k.GPU_UUID,driver=k.GPU_DRIVER,processes=rows,
        resource=dict(memory_used_bytes=1000 if not rows else rows[0]['used_gpu_memory_bytes']),
        native_inventory=native_inventory(rows))
    refresh(value)
    return value

def refresh(point):
    point['native_inventory']=native_inventory(point['processes'])
    for i,call in enumerate(point['native_inventory']['calls']):
        call.update(start_ns=point['query_start_ns']+10+i*10,end_ns=point['query_start_ns']+15+i*10)
    point['sampler_transport']=dict(returncode=0,stdout=json.dumps(dict(status='valid',processes=point['processes'],resource=point['resource'],native_inventory=point['native_inventory'])),stderr='')


def group(stamp, rows=(), count=3):
    return [sample(stamp+i*600_000_000,rows) for i in range(count)]


def fixture():
    """Full emitter-shaped record, with synthetic binaries and point traces."""
    plan=k.load_plan()
    before=group(1_000_000_000,count=2)
    record=dict(schema_version=1,study_id=k.STUDY_ID,status='qualified',gate_passed=True,
        supervisor_closed=True,supervisor_returncode=0,
        supervisor_cleanup=dict(subreaper_enabled=True,group_empty=True,timed_out=False,
            descendants_present_after_observer_exit=False,adopted_children_reaped=[]),
        public_proof=dict(plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),source_pin_sha256='a'*64),
        gpu_uuid=k.GPU_UUID,driver=k.GPU_DRIVER,observer_pid=100,observer_runtime_imports=dict(torch=False,triton=False),
        baseline_device_memory_used_bytes=1000,before_empty_samples=before,contexts=[],scope='CPU SYNTHETIC FIXTURE')
    for i,allocation in enumerate(k.ALLOCATIONS):
        stamp=10_000_000_000+i*20_000_000_000; nonce=('%02x'%(i+1))*16;pid=200+i;owner=10000+i
        identity=dict(local_pid=pid,nspid=[pid],pid_namespace_inode=777,proc_starttime_ticks=800+i,nonce=nonce)
        nodes=list(range(1,65));edges=[[a,a+1] for a in range(1,64)]
        graph=child.validate_graph(nodes,[0]*64,edges);graph['api_calls']=[dict(status=0)]*68
        grid=1056;indices=child.canary_indices(allocation,grid)
        canary=dict(indices=indices,expected=i+1,observed=[i+1]*len(indices),valid=True)
        artifacts={}
        for name in ['ptx','cubin','ttgir']:
            data=('CPU SYNTHETIC '+name).encode();artifacts[name]=dict(base64=base64.b64encode(data).decode(),sha256=k.sha(data),size_bytes=len(data))
        ready=dict(kind='ready',**identity,gpu_uuid=k.GPU_UUID,driver=k.GPU_DRIVER,
            environment=dict(torch='2.14.0+cu126',torch_cuda='12.6',triton='3.8.0',python='3.12.16',compute_capability=[9,0],device_count=1),
            memory=dict(allocation_bytes=allocation,free_bytes=5*k.GiB),graph_node_count=64,graph=graph,
            fill_launch=dict(grid=grid,actual_sm_count=132,block_elements=65536,num_warps=8,index_dtype='int64',persistent_grid_stride=True),
            native_library_maps=[dict(mapped_path='/usr/lib/libcuda.so.550.144.03',pathname_matches_maps_identity=True,
                pathname_file_sha256=k.RUNTIME_DRIVER_SHA256,size_bytes=k.RUNTIME_DRIVER_SIZE)],
            fill_codegen=dict(num_warps=8,n_regs=12,n_spills=0,artifacts=artifacts),
            initialization=dict(fill_launches=1,logical_bytes_written=allocation,device_sync=True,canary=copy.deepcopy(canary)))
        rows=[dict(pid=owner,type='C',process_name='',used_gpu_memory_bytes=allocation+k.GiB)]
        done=dict(kind='done',nonce=nonce,local_pid=pid,graph_node_count=64,graph_replays=64,fill_nodes=4096,
            allocation_bytes=allocation,logical_bytes_written=allocation*4096,device_sync=True,canary_valid=True,
            work_start_ns=stamp+2_000_000_000,work_end_ns=stamp+5_000_000_000,canary=copy.deepcopy(canary))
        after=group(stamp+8_000_000_000,count=2)
        record['contexts'].append(dict(index=i,allocation_bytes=allocation,nonce=nonce,before_empty_samples=before,
            spawn_pid=pid,launch_identity=identity,ready=ready,pre_samples=group(stamp,rows),
            during_samples=group(stamp+2_100_000_000,rows),post_samples=group(stamp+5_100_000_000,rows),
            child_done=done,exit=dict(waited=True,returncode=0,finished_ns=stamp+7_000_000_000),
            release_sent=True,after_empty_samples=after,memory_restored=True))
        before=after
    return plan,record


class ProtocolCPU(unittest.TestCase):
    def test_complete_blank_name_lifecycles_pass_without_pid_translation(self):
        plan,record=fixture()
        for context in record['contexts']:
            for stage in ('pre_samples','during_samples','post_samples'):
                for point in context[stage]:
                    point['processes'][0]['process_name']=''
                    refresh(point)
        self.assertTrue(k.validate_completed_record(plan,record)['qualified'])

    def test_predecessor_hash_and_explicit_name_policy_are_frozen(self):
        for path,value in [(('registration','prior_context_record_sha256'),'0'*64),(('sampling','process_name_policy'),'infer local name')]:
            plan=k.load_plan();plan[path[0]][path[1]]=value
            with self.assertRaises(ValueError):k.validate_plan(plan)

    def test_emitter_zero_based_contexts_and_different_pid_domains_pass(self):
        plan,record=fixture();result=k.validate_completed_record(plan,record)
        self.assertTrue(result['qualified']);self.assertEqual(result['contexts_observed'],3)
        self.assertNotEqual(record['contexts'][0]['spawn_pid'],result['behavioral_owner_pids'][0])

    def test_child_source_gate_calls_cpu_preparation_before_returning_capability(self):
        with mock.patch.object(k,'prepare',return_value='SEALED') as prepare,mock.patch.object(k,'require_prepared',return_value={'CPU':True}):
            self.assertEqual(k.validate_child_source_gate({},Path('/CPU/PIN')),{'CPU':True})
        self.assertEqual(prepare.call_args.args[1].source_pin,Path('/CPU/PIN'))

    def test_draft_refuses_before_git_or_gpu(self):
        plan=k.load_plan();plan['registered']=False
        with mock.patch.object(k,'_git_blob',side_effect=AssertionError('No Git in refusal')):
            with self.assertRaisesRegex(ValueError,'registered=false'):k.prepare(plan,type('Args',(),{'source_pin':Path('/CPU')})())

    def test_strict_json_rejects_duplicate_nonfinite_and_exponent_overflow(self):
        for raw in [b'{"x":1,"x":2}',b'{"x":NaN}',b'{"x":1e999}']:
            with self.assertRaises(ValueError):k.strict_json(raw)

    def test_raw_xml_cannot_be_replaced_by_claimed_process_rows(self):
        plan,record=fixture();record['contexts'][0]['pre_samples'][0]['native_inventory']=native_inventory([])
        with self.assertRaisesRegex(ValueError,'original native buffers'):k.validate_completed_record(plan,record)

    def test_raw_query_crossing_work_end_is_not_a_during_sample(self):
        plan,record=fixture();c=record['contexts'][0];s=c['during_samples'][-1];s['query_end_ns']=c['child_done']['work_end_ns']+1
        with self.assertRaisesRegex(ValueError,'outside GPU work'):k.validate_completed_record(plan,record)

    def test_context_cleanup_graph_canary_driver_and_identity_mutations_refuse(self):
        mutations=[lambda c:c.update(index=1),lambda c:c['exit'].update(returncode=1),
            lambda c:c['ready']['graph'].update(edges=c['ready']['graph']['edges'][:-1]),
            lambda c:c['ready']['native_library_maps'][0].update(pathname_file_sha256='b'*64),
            lambda c:c['ready']['memory'].update(free_bytes=k.GiB),
            lambda c:c['child_done']['canary']['observed'].__setitem__(0,99),
            lambda c:c['ready']['fill_codegen']['artifacts']['cubin'].update(sha256='0'*64),
            lambda c:c['ready'].update(proc_starttime_ticks=9999)]
        for mutate in mutations:
            plan,record=fixture();mutate(record['contexts'][0])
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):k.validate_completed_record(plan,record)

    def test_observer_imported_runtime_fails_and_partial_failure_is_not_positive(self):
        plan,record=fixture();record['observer_runtime_imports']['torch']=True
        with self.assertRaises(ValueError):k.validate_completed_record(plan,record)
        record.update(status='inconclusive',gate_passed=False,supervisor_returncode=3,inconclusive_reason='CPU fixture stop')
        self.assertFalse(k.validate_completed_record(plan,record)['qualified'])

    def test_reused_pid_and_small_memory_step_fail(self):
        plan,record=fixture()
        for s in record['contexts'][1]['pre_samples']+record['contexts'][1]['during_samples']+record['contexts'][1]['post_samples']:
            s['processes'][0]['pid']=10000;refresh(s)
        with self.assertRaisesRegex(ValueError,'reused'):k.validate_completed_record(plan,record)


if __name__=='__main__':unittest.main()
