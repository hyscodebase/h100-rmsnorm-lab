"""CPU-only runtime/endpoint integration. Fabricated graphs are not GPU evidence."""
import argparse
import ast
import builtins
from contextlib import contextmanager
import copy
import os
from pathlib import Path
import types
import unittest
from unittest.mock import Mock,patch

import energy_counter as e
import graph_metadata as gm
import protocol as p
import runtime as r


class Clock:
    def __init__(self):
        self.ns=10_000_000_000
        self.offset=1_700_000_000_000_000_000
    def perf(self):
        self.ns+=100_000
        return self.ns
    def epoch(self):
        self.ns+=100_000
        return self.offset+self.ns


class Counter:
    def __init__(self,clock,*,invalid_open=False,invalid_close=False,external_before=False,external_after=False,long_query=False,stale_open=False,same_energy=False):
        self.clock=clock;self.reads=0;self.snapshots=0;self.log=[]
        self.invalid_open=invalid_open;self.invalid_close=invalid_close
        self.external_before=external_before;self.external_after=external_after;self.long_query=long_query
        self.stale_open=stale_open;self.same_energy=same_energy
    def resource_snapshot(self):
        self.snapshots+=1;self.log.append('resource'+str(self.snapshots))
        other=self.external_before if self.snapshots==1 else self.external_after
        rows=[dict(pid=os.getpid())]+([dict(pid=os.getpid()+12345)] if other else [])
        return dict(status='recorded',processes=dict(status='recorded',available=True,rows=rows),
                    scope='CPU-only fabricated point snapshot')
    def read_endpoint(self):
        self.reads+=1;self.log.append('endpoint'+str(self.reads))
        before=e.clock_sandwich();start=self.clock.perf()
        self.clock.ns+=200_000_000 if self.long_query and self.reads==2 else 100_000
        end=self.clock.perf();after=e.clock_sandwich()
        invalid=self.invalid_open if self.reads==1 else self.invalid_close
        return dict(field_id=83,status='field_error' if invalid else 'valid',api_status=0,field_status=3 if invalid else 0,
            value_type=3,energy_mj=None if invalid else (5000 if self.same_energy else self.reads*5000),
            timestamp_us=(self.clock.offset+start+50_000-(60_000_000 if self.stale_open and self.reads==1 else 0))//1000,
            latency_usec=0,api_call_start_ns=start,api_call_end_ns=end,clock_before=before,clock_after=after)


def fake_cuda(clock,failure_at=None):
    cuda=types.SimpleNamespace(current='default',constructors=[],event_streams=[])
    stream=types.SimpleNamespace(synchronize=lambda:None)
    @contextmanager
    def use(target):
        previous,cuda.current=cuda.current,target
        try:yield
        finally:cuda.current=previous
    class Event:
        def __init__(self,**kwargs):cuda.constructors.append(kwargs)
        def record(self,target):
            if cuda.current is not target:raise AssertionError('Event current stream mismatch')
            cuda.event_streams.append(target)
        def synchronize(self):pass
        def elapsed_time(self,other):return 8.0  # CPU-only fixture:8 fake1-ms replays.
    calls=[]
    class Graph:
        def replay(self):
            if cuda.current is not stream:raise AssertionError('Replay escaped current stream')
            calls.append(cuda.current);clock.ns+=1_000_000
            if len(calls)==failure_at:raise RuntimeError('CPU-only replay failure')
    cuda.stream,cuda.Event=use,Event
    return types.SimpleNamespace(cuda=cuda),stream,Graph(),calls


class RuntimeContractCPU(unittest.TestCase):
    def measure(self,*,bursts=2,failure_at=None,**counter_options):
        clock=Clock();counter=Counter(clock,**counter_options)
        torch,stream,graph,calls=fake_cuda(clock,failure_at)
        self.assertIs(r.time,e.time)
        with patch.object(r.time,'perf_counter_ns',side_effect=clock.perf),patch.object(r.time,'time_ns',side_effect=clock.epoch):
            result=r._measure(torch,graph,stream,bursts,counter=counter,energy_api=e)
        return result,counter,calls,torch

    def test_one_fake_clock_real_pair_validator_and_same_stream_for_all_work(self):
        result,counter,calls,torch=self.measure(bursts=3)
        self.assertEqual(len(calls),24)
        self.assertEqual(result['graph_replays'],24)
        self.assertEqual(result['energy']['status'],'valid')
        self.assertEqual(result['energy_admission']['status'],'valid')
        self.assertEqual(result['work_clock'],'time.perf_counter_ns')
        self.assertEqual(counter.log,['resource1','endpoint1','endpoint2','resource2'])
        self.assertEqual(torch.cuda.current,'default')
        self.assertTrue(torch.cuda.constructors[1]['blocking'])
        self.assertLessEqual(result['energy']['timestamp_padding_ns'],50_000_000)
        self.assertGreater(result['energy']['delta_mj'],0)

    def test_four_period_fake_runtime_payload_passes_actual_closed_record_schema(self):
        plan=p.load_plan();periods=[]
        for index,backend in enumerate(plan['timing']['order_balance']['7301']['backend_order']):
            measured,_,_,_=self.measure(bursts=2)
            measured.update(index=index,backend=backend,pool=1,
                            validation=dict(active_pool_outputs_bit_exact=True))
            periods.append(measured)
        record=dict(study_id=p.STUDY_ID,mode='timing',pool=1,seed=7301,status='measured',gate_passed=True,
                    supervisor_closed=True,energy_admitted=True,performance_collection=True,periods=periods,
                    validation={name:True for name in ('reference_outputs_bit_exact','active_pool_outputs_bit_exact',
                        'source_hashes_stable','source_pointers_stable','graph_topology_valid')},
                    telemetry=dict(status='endpoint_and_boundary_snapshots'))
        p.validate_completed_record(plan,record,mode='timing',pool=1,seed=7301,replay_bursts_per_period=2)
        record['periods'][0]['energy']['delta_mj']+=1
        with self.assertRaisesRegex(ValueError,'reproduce'):
            p.validate_completed_record(plan,record,mode='timing',pool=1,seed=7301,replay_bursts_per_period=2)

    def test_opening_invalid_retains_raw_and_never_replays(self):
        result,counter,calls,torch=self.measure(invalid_open=True)
        self.assertFalse(result['work_performed']);self.assertEqual(calls,[])
        self.assertEqual(counter.reads,1);self.assertEqual(counter.snapshots,2)
        self.assertIsNone(result['energy_opening']['energy_mj'])
        self.assertEqual(result['energy_admission']['status'],'inconclusive')
        self.assertEqual(torch.cuda.current,'default')

    def test_bad_closing_retains_finite_work_without_automatic_retry_or_zero_energy(self):
        result,counter,calls,_=self.measure(invalid_close=True)
        self.assertEqual(len(calls),16);self.assertEqual(counter.reads,2)
        self.assertEqual(result['energy']['status'],'inconclusive')
        self.assertIsNone(result['energy']['delta_mj'])
        self.assertEqual(result['energy_admission']['status'],'inconclusive')
        self.assertGreater(result['wall_seconds'],0)

    def test_field_timestamp_admission_does_not_substitute_long_api_envelope(self):
        result,_,calls,_=self.measure(long_query=True)
        self.assertEqual(len(calls),16)
        self.assertEqual(result['energy']['status'],'valid')
        self.assertGreater(result['energy']['api_envelope_padding_ns'],50_000_000)
        self.assertLess(result['energy']['timestamp_padding_ns'],50_000_000)

    def test_stale_field_timestamp_is_inconclusive_even_with_short_api_envelope(self):
        result,counter,calls,_=self.measure(stale_open=True)
        self.assertEqual(len(calls),16);self.assertEqual(counter.reads,2)
        self.assertEqual(result['energy']['status'],'inconclusive')
        self.assertEqual(result['energy']['reason'],'timestamp_padding_exceeds_limit')
        self.assertGreater(result['energy']['timestamp_padding_ns'],50_000_000)
        self.assertLess(result['energy']['api_envelope_padding_ns'],50_000_000)

    def test_nonadvancing_counter_retains_no_delta_without_retry(self):
        result,counter,calls,_=self.measure(same_energy=True)
        self.assertEqual(len(calls),16);self.assertEqual(counter.reads,2)
        self.assertEqual(result['energy']['status'],'inconclusive')
        self.assertEqual(result['energy']['reason'],'counter_nonadvancing')
        self.assertIsNone(result['energy']['delta_mj'])

    def test_external_process_before_work_prevents_measurement(self):
        result,counter,calls,_=self.measure(external_before=True)
        self.assertFalse(result['work_performed']);self.assertEqual(calls,[])
        self.assertEqual(counter.reads,0)
        self.assertEqual(result['energy_admission']['status'],'inconclusive')

    def test_external_process_after_work_keeps_valid_counter_pair_but_blocks_admission(self):
        result,_,calls,_=self.measure(external_after=True)
        self.assertEqual(len(calls),16)
        self.assertEqual(result['energy']['status'],'valid')
        self.assertEqual(result['energy_admission']['status'],'inconclusive')

    def test_runtime_exception_preserves_endpoints_and_restores_stream(self):
        clock=Clock();counter=Counter(clock);torch,stream,graph,calls=fake_cuda(clock,3);save=Mock()
        with patch.object(r.time,'perf_counter_ns',side_effect=clock.perf),patch.object(r.time,'time_ns',side_effect=clock.epoch):
            with self.assertRaisesRegex(RuntimeError,'replay failure'):
                r._measure(torch,graph,stream,2,counter=counter,energy_api=e,on_error=save)
        self.assertEqual(len(calls),3);self.assertEqual(counter.reads,2)
        self.assertEqual(torch.cuda.current,'default');save.assert_called_once()
        self.assertIn('energy_closing',save.call_args.args[0])

    def test_pilot_support_probe_requires_both_counter_and_timestamp_advancement(self):
        opening=dict(energy_mj=10,timestamp_us=100)
        self.assertEqual(r._counter_advancement(opening,dict(energy_mj=11,timestamp_us=101))['status'],'valid')
        for closing in (dict(energy_mj=10,timestamp_us=101),dict(energy_mj=11,timestamp_us=100),
                        dict(energy_mj=9,timestamp_us=101),dict(energy_mj=True,timestamp_us=101)):
            self.assertEqual(r._counter_advancement(opening,closing)['status'],'inconclusive')

    def test_dedicated_support_and_pilot_payload_match_actual_schema(self):
        plan=p.load_plan();clock=Clock();counter=Counter(clock);torch,stream,graph,_=fake_cuda(clock)
        checks={name:True for name in ('reference_outputs_bit_exact','active_pool_outputs_bit_exact',
                                       'source_hashes_stable','source_pointers_stable','graph_topology_valid')}
        with patch.object(r.time,'perf_counter_ns',side_effect=clock.perf),patch.object(r.time,'time_ns',side_effect=clock.epoch):
            opening=counter.read_endpoint()
            work=r._measure(torch,graph,stream,plan['pilot']['counter_probe_bursts'])
            closing=counter.read_endpoint()
            conditions=[]
            for backend in 'AB':
                samples=[]
                for index in range(5):
                    sample=r._measure(torch,graph,stream,1);sample.update(index=index,replay_count=8)
                    samples.append(sample)
                conditions.append(dict(backend=backend,pool=1,samples=samples))
        support=r._counter_advancement(opening,closing)
        support.update(r.logical_work(8));support.update(work=work,closing_status=e.reading_status(closing),
                    pre_validation=checks,post_validation=checks)
        record=dict(study_id=p.STUDY_ID,mode='pilot',pool=None,seed=7300,status='qualified',gate_passed=True,
                    supervisor_closed=True,periods=[],validation=checks,pilot_conditions=conditions,
                    energy_counter_probe=opening,counter_support_qualification=support,
                    calibration=r.derive_work(conditions))
        p.validate_completed_record(plan,record,mode='pilot',pool=None,seed=7300)
        record['counter_support_qualification']['norm_calls']-=1
        with self.assertRaises(ValueError):
            p.validate_completed_record(plan,record,mode='pilot',pool=None,seed=7300)

    def test_inconclusive_status_preserves_numerical_observations_without_relabeling_failure(self):
        record=dict(periods=[{'CPU_ONLY':True}],validation=dict(active_pool_outputs_bit_exact=True));save=Mock()
        r._energy_failure(record,'CPU-only invalid endpoint',save)
        self.assertEqual(record['status'],'energy_inconclusive');self.assertFalse(record['gate_passed'])
        self.assertTrue(record['validation']['active_pool_outputs_bit_exact']);self.assertEqual(len(record['periods']),1)
        save.assert_called_once()

    def test_unprepared_refuses_before_energy_or_gpu_imports(self):
        original=builtins.__import__
        def cpu_only(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','triton','reset_kernel','energy_counter'):
                raise AssertionError('Runtime import before capability')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=cpu_only),patch.object(r.gpu_lock,'assert_supervised_worker') as lock:
            with self.assertRaisesRegex(ValueError,'verified protocol capability'):
                r.run_prepared({},None,argparse.Namespace(mode='pilot'),{},{},Mock())
            lock.assert_not_called()

    def test_shared_lock_precedes_counter_import(self):
        for name in ('assert_supervised_worker','assert_retained_for_runtime'):
            with patch.object(p,'require_prepared',return_value={}),patch.object(r.gpu_lock,'assert_supervised_worker'), \
                 patch.object(r.gpu_lock,'assert_retained_for_runtime'),patch.object(r.gpu_lock,name,side_effect=ValueError('CPU-only lock')):
                with self.assertRaisesRegex(ValueError,'CPU-only lock'):
                    r.run_prepared({},object(),argparse.Namespace(mode='pilot'),{},{},Mock())

    def test_two_condition_p1_calibration_and_all_r8_counts(self):
        conditions=[dict(backend=b,pool=1,samples=[dict(replay_count=8,wall_seconds=w,cuda_event_seconds=d) for _ in range(5)])
                    for b,w,d in (('A',.21,.2),('B',.22,.21))]
        result=r.derive_work(conditions);self.assertEqual(result['replay_bursts_per_period'],150)
        self.assertAlmostEqual(result['slowest_projected_wall_seconds'],33.0)
        self.assertEqual(r.logical_work(150)['norm_calls'],150*8*1152)
        conditions[1]['pool']=64
        with self.assertRaises(ValueError):r.derive_work(conditions)

    def test_source_has_no_period_sampler_or_old_energy_entrypoint(self):
        source=Path(r.__file__).read_text();tree=ast.parse(source)
        self.assertFalse(any(isinstance(x,ast.ClassDef) and x.name=='NvmlSampler' for x in tree.body))
        self.assertNotIn('nvmlDeviceGetTotalEnergyConsumption',source)
        self.assertNotIn('threading',source)
        self.assertNotIn('monotonic_ns',ast.get_source_segment(Path(e.__file__).read_text(),next(x for x in ast.parse(Path(e.__file__).read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='clock_sandwich')))

    def test_graph_serial_geometry_is_bounded_and_handle_independent(self):
        a=gm.validate_snapshot([1,2,3],[0]*3,[[1,2],[2,3]],expected_nodes=3)
        b=gm.validate_snapshot([8,6,7],[0]*3,[[6,7],[7,8]],expected_nodes=3)
        self.assertEqual(a['canonical_geometry_sha256'],b['canonical_geometry_sha256'])
        with self.assertRaises(ValueError):gm.validate_snapshot([1,2,3],[0]*3,[[1,2],[1,3]],expected_nodes=3)


if __name__=='__main__':unittest.main(verbosity=2)
