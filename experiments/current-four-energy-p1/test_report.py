"""CPU-only tests for the independent offline pipeline reporter.

Every record below is fabricated in memory. It is not a CUDA execution, a
qualification, a timing measurement, or publication evidence. No repository
scientific result is created or modified, and no Git/SSH/runtime is invoked.

Run with: python3 -B experiments/current-four-energy-p1/test_report.py
"""
import builtins
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock
from datetime import datetime
import tempfile
import test_campaign as cf


HERE = Path(__file__).resolve().parent


def sha(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def load_report():
    """Import only offline source, with network/process/GPU entry blocked."""
    original_import = builtins.__import__

    def cpu_import(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "triton", "runtime", "reset_kernel"):
            raise AssertionError("CPU reporter test attempted a GPU/runtime import")
        return original_import(name, *args, **kwargs)

    spec = importlib.util.spec_from_file_location("pipeline_offline_report_under_test", HERE / "report.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous_path = list(sys.path)
    try:
        sys.path.insert(0, str(HERE))
        with mock.patch("builtins.__import__", side_effect=cpu_import), \
                mock.patch("subprocess.run", side_effect=AssertionError("No process execution in CPU report fixture")), \
                mock.patch("subprocess.Popen", side_effect=AssertionError("No process execution in CPU report fixture")):
            spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
    return module


report = load_report()


def plan_fixture():
    # Only the JSON workload is read. Its live registration is never executed.
    return json.loads((HERE / "plan.json").read_bytes())


def pilot_conditions():
    """Six synthetic R8 condition rows; outliers must not change the median."""
    result = []
    for index, (backend, pool) in enumerate((b, p) for b in ("A", "B") for p in (1,)):
        event = 0.2 + index * 0.01
        wall = event * 1.05
        samples = [dict(replay_count=8, cuda_event_seconds=event * factor,
                        wall_seconds=wall * factor) for factor in (0.5, 1.0, 1.0, 1.0, 4.0)]
        result.append(dict(backend=backend, pool=pool, samples=samples))
    return result


def validation_fixture(pool, source_hashes):
    return dict(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                source_hashes_stable=True, source_pointers_stable=True,
                source_hashes=copy.deepcopy(source_hashes),
                reference_output_sha256=[sha(b"synthetic reference x"), sha(b"synthetic reference residual")],
                comparison_temporary_peak_bytes=40 * (1 << 20),
                comparison_temporary_limit_bytes=64 * (1 << 20),
                element_comparisons=4 * pool * 2048 * 4096,
                backend_results={backend: dict(slots_checked=pool,
                                               normalized_output_mismatches=[0] * pool,
                                               updated_residual_mismatches=[0] * pool,
                                               first_differences=[])
                                 for backend in ("A", "B")})


def graph_fixture(offset=0):
    """A real-size but entirely synthetic serial topology, without CUDA."""
    nodes = [offset + index + 1 for index in range(2304)]
    geometry = dict(node_types=[0] * 2304, chain_edges=[[i, i + 1] for i in range(2303)])
    return dict(status="validated", raw_graph_handle=offset + 9999,
                library_loaded_by_helper=False, cudart_path="/synthetic/torch/lib/libcudart.so.12",
                runtime_version=12060, reported_node_count=2304, reported_edge_count=2303,
                node_type_query_statuses=[0] * 2304,
                api_calls=[dict(function=name, phase=phase, status=0)
                           for name, phase in (("cudaRuntimeGetVersion", "version"),
                                               ("cudaGraphGetNodes", "count"),
                                               ("cudaGraphGetNodes", "data"),
                                               ("cudaGraphGetEdges", "count"),
                                               ("cudaGraphGetEdges", "data"))],
                node_count=2304, edge_count=2303, kernel_node_count=2304,
                single_serial_chain=True, node_type_counts={"0": 2304},
                canonical_geometry_sha256=sha(canonical(geometry)), nodes=nodes,
                node_types=[0] * 2304, edges_by_node_index=geometry["chain_edges"])


def telemetry_fixture(start=1000.0, duration=32.0):
    samples = [dict(status="valid", monotonic_seconds=start + index,
                    scheduled_monotonic_seconds=start + index,
                    query_end_monotonic_seconds=start + index + 0.001,
                    unix_time_seconds=1_800_000_000 + start + index,
                    within_period=True, utilization_percent=90, memory_utilization_percent=75,
                    power_watts=400, memory_used_bytes=78 * (1 << 30),
                    memory_total_bytes=80 * (1 << 30), memory_free_bytes=2 * (1 << 30),
                    temperature_c=70) for index in range(int(duration) + 1)]
    return dict(status="recorded", interval_seconds=1, sample_count=len(samples),
                samples=samples, coverage_complete=True)


def add_energy(period,index,backend):
    cf.synthetic_energy_period(period,index)
    # Explicit fabricated 10% gross saving, not measured GPU evidence.
    period['energy_closing']['energy_mj'] = period['energy_opening']['energy_mj'] + (900000 if backend == 'B' else 1000000)
    start,end = period['work_start_ns'],period['work_end_ns']
    period['wall_seconds'] = (end-start)/1e9
    period['period_start_monotonic_seconds'],period['period_end_monotonic_seconds'] = start/1e9,end/1e9
    count = len(period['bursts'])
    for i,burst in enumerate(period['bursts']):
        burst.update(start_monotonic_seconds=(start+(end-start)*i/count)/1e9,
                     end_monotonic_seconds=(start+(end-start)*(i+1)/count)/1e9)
    period['resource_before']['query_end_ns'] = period['energy_opening']['api_call_start_ns']-1000
    period['resource_after']['query_start_ns'] = period['energy_closing']['api_call_end_ns']+1000
    period['energy'] = report.ec.validate_pair(period['energy_opening'],period['energy_closing'],start,end,
                                               expected_rows=period['normalized_rows'])
    period['energy_admission'] = dict(status='valid',counter_pair_status='valid',reason=None)
    return period


def period_fixture(pool, seed, index, backend, source_hashes, *, wall_gain=1.10, cuda_gain=1.10):
    bursts = 2
    wall = 36.0 / (wall_gain if backend == "B" else 1)
    event = 32.0 / (cuda_gain if backend == "B" else 1)
    begin = 1000.0 + index * 50
    calls = bursts * 8 * 1152
    rows = calls * 2048
    validation = validation_fixture(pool, source_hashes)
    period = dict(index=index, backend=backend, pool=pool, replay_bursts=bursts,
                graph_replays=bursts * 8, reset_calls=calls, norm_calls=calls,
                normalized_rows=rows, modeled_xr_bytes=rows * 4096 * 16,
                wall_seconds=wall, cuda_event_seconds=event,
                calling_thread_cpu_ns=100_000_000, process_cpu_ns=150_000_000,
                cpu_scope="calling-thread loop including inter-burst bookkeeping; validation/capture/checkpoint excluded",
                period_start_monotonic_seconds=begin, period_end_monotonic_seconds=begin + wall,
                period_start_unix_time_seconds=1_800_000_000 + begin,
                period_end_unix_time_seconds=1_800_000_000 + begin + wall,
                clock_correlation=dict(monotonic_seconds=begin, unix_time_seconds=1_800_000_000 + begin),
                end_event_constructor_request=dict(enable_timing=True, blocking=True, interprocess=False),
                event_flag_observation="Python constructor invocation; no CUDA event-flags getter used",
                bursts=[dict(index=i, graph_replays=8, cuda_event_seconds=event / bursts,
                             start_monotonic_seconds=begin + i * wall / bursts,
                             end_monotonic_seconds=begin + (i + 1) * wall / bursts)
                        for i in range(bursts)],
                telemetry=telemetry_fixture(begin, wall),
                pre_validation=copy.deepcopy(validation), validation=validation)


    return add_energy(period,index,backend)


def timing_record(plan, pool=1, seed=7301, *, wall_gain=1.10, cuda_gain=1.10):
    source_hashes = {name: sha(("synthetic " + name + " " + str(seed)).encode())
                     for name in ("src_x", "src_r", "weight")}
    order = plan["timing"]["order_balance"][str(seed)]["backend_order"]
    periods = [period_fixture(pool, seed, index, backend, source_hashes,
                              wall_gain=wall_gain, cuda_gain=cuda_gain)
               for index, backend in enumerate(order)]
    samples = [row for period in periods for row in period["telemetry"]["samples"]]
    record = dict(CPU_ONLY_SYNTHETIC_FIXTURE=True, study_id=plan["study_id"],
                  mode="timing", pool=pool, seed=seed, status="measured", gate_passed=True,
                  supervisor_closed=True, supervisor_returncode=0, performance_collection=True,
                  timing_admitted=True, periods=periods, pilot_conditions=[],
                  started_utc="2026-01-01T00:00:00+00:00", finished_utc="2026-01-01T00:05:00+00:00",
                  supervisor_closed_utc="2026-01-01T00:05:01+00:00",
                  validation=dict(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                                  source_hashes_stable=True, source_pointers_stable=True, graph_topology_valid=True),
                  immutable_source_hashes=source_hashes,
                  source_recipe=dict(seed=seed, method="CPU-only synthetic fixture", shared_between_implementations=True),
                  pool_bytes_both_implementations=72 * (1 << 30),
                  reset_qualification=dict(x_bit_mismatches=0, residual_bit_mismatches=0),
                  resources=dict(before_allocation=dict(free_bytes=82 * (1 << 30)),
                                 after_all_capture=dict(free_bytes=5 * (1 << 30)),
                                 after_complete=dict(free_bytes=5 * (1 << 30)),
                                 max_recorded_allocator_peak_bytes=74 * (1 << 30)),
                  graphs={backend + "-p" + str(pool): graph_fixture(10000 if backend == "B" else 0)
                          for backend in ("A", "B")},
                  telemetry=dict(status="recorded", interval_seconds=1, sample_count=len(samples),
                                 samples=samples, coverage_complete=True,
                                 periods=[period["telemetry"] for period in periods]))
    manifest = manifest_fixture()
    record["environment"] = dict(**manifest["gpu"], **manifest["software"])
    driver = dict(mapped_path="/synthetic/libcuda.so.550", resolved_path=manifest["runtime_driver_file"]["resolved_path"],
                  pathname_matches_maps_identity=True,
                  pathname_file_sha256=manifest["runtime_driver_file"]["sha256"],
                  size_bytes=manifest["runtime_driver_file"]["size_bytes"])
    record["runtime_library_maps"] = {stage: dict(status="recorded", libraries=[copy.deepcopy(driver)])
                                      for stage in ("after_environment_query", "after_extension_load", "after_complete")}
    record["compiled_codegen"], record["compiled_artifacts"] = {}, {}
    for label in ("reset", "candidate"):
        if label == "candidate":
            metadata = copy.deepcopy(plan["registration"]["qualified_candidate_codegen"])
            artifacts = metadata["artifact_sha256"]
            cubin = artifacts["cubin"]
        else:
            cubin = sha(b"synthetic reset cubin metadata")
            artifacts = dict(cubin=cubin, ptx=sha(b"synthetic reset PTX metadata"))
            metadata = dict(artifact_sha256=artifacts, num_warps=8, n_regs=37, n_spills=0)
        record["compiled_codegen"][label] = metadata
        for kind, digest in artifacts.items():
            name = label + "-" + cubin + "-" + digest + "." + kind
            record["compiled_artifacts"][name] = dict(path="/synthetic/record-artifacts/" + name, sha256=digest)
    record['energy_admitted'] = True
    record['telemetry'] = dict(status='endpoint_and_boundary_snapshots')
    return record


def manifest_fixture():
    return dict(gpu=dict(uuid="GPU-CPU-ONLY-SYNTHETIC", name="CPU-only fabricated H100 label", driver="550.144.03"),
                software=dict(torch="2.14.0+cu126", torch_cuda="12.6", python="3.12.16", triton="3.7.0"),
                runtime_driver_file=dict(resolved_path="/synthetic/libcuda.so.550", sha256=sha(b"synthetic driver metadata"),
                                         size_bytes=123456))


def grid(plan, **kwargs):
    return {("timing", pool, seed): timing_record(plan, pool, seed, **kwargs)
            for pool in plan["tensor"]["pool_sizes"] for seed in plan["timing"]["heldout_seeds"]}


def pilot_record(plan):
    record = timing_record(plan)
    record.update(mode='pilot',pool=None,seed=7300,status='qualified',performance_collection=False,
                  energy_admitted=False,periods=[],pilot_conditions=[],telemetry=dict(status='not_collected'))
    def measured(bursts,backend):
        block = period_fixture(1,7300,0,backend,record['immutable_source_hashes'])
        calls = bursts*8*1152;start,end = block['period_start_monotonic_seconds'],block['period_end_monotonic_seconds']
        block.update(replay_bursts=bursts,graph_replays=bursts*8,norm_calls=calls,reset_calls=calls,
                     normalized_rows=calls*2048,modeled_xr_bytes=calls*2048*4096*16)
        block['bursts'] = [dict(index=i,graph_replays=8,cuda_event_seconds=block['cuda_event_seconds']/bursts,
            start_monotonic_seconds=start+(end-start)*i/bursts,end_monotonic_seconds=start+(end-start)*(i+1)/bursts) for i in range(bursts)]
        return block
    for backend in 'AB':
        samples = [dict(measured(1,backend),index=i,replay_count=8) for i in range(5)]
        record['pilot_conditions'].append(dict(backend=backend,pool=1,samples=samples,
            pre_validation=[copy.deepcopy(s['pre_validation']) for s in samples]))
    record['calibration'] = report.calibration(record['pilot_conditions'])
    work = measured(8,'A');opening,closing = work['energy_opening'],work['energy_closing']
    record['energy_counter_probe'] = opening
    record['counter_support_qualification'] = dict(status='valid',opening=opening,closing=closing,
        closing_status=report.ec.reading_status(closing),work=work,
        pre_validation=copy.deepcopy(work['pre_validation']),post_validation=copy.deepcopy(work['validation']),
        **{n:work[n] for n in ('replay_bursts','graph_replays','reset_calls','norm_calls','normalized_rows')})
    return record


class EnergyReportCPU(unittest.TestCase):
    def setUp(self):
        self.plan = plan_fixture()

    def test_strict_json_and_false_registration_refuse_before_evidence_or_outputs(self):
        for raw in (b'{"a":1,"a":2}',b'{"a":NaN}',b'{"a":1e999}'):
            with self.subTest(raw=raw),self.assertRaises(ValueError): report.strict_json(raw)
        plan = copy.deepcopy(self.plan);plan['registered'] = False
        reader = mock.Mock();reader.read.return_value = canonical(plan)
        with mock.patch.object(report,'prior_pipeline_inputs',side_effect=AssertionError('No evidence before false guard')):
            with self.assertRaisesRegex(ValueError,'registered=false'): report.source_inputs(reader)
        self.assertEqual(reader.read.call_count,1)

    def test_two_condition_calibration_uses_medians_and_refuses_invalid_or_wall_cap(self):
        conditions = pilot_conditions();derived = report.calibration(conditions)
        self.assertEqual(len(derived['condition_projections']),2)
        self.assertEqual(derived['replay_bursts_per_period'],150)
        self.assertAlmostEqual(derived['slowest_projected_wall_seconds'],33.075)
        for change in ('missing','duplicate','zero','nan','wrong_replays','cap'):
            rows = copy.deepcopy(conditions)
            if change == 'missing': rows.pop()
            elif change == 'duplicate': rows[-1] = copy.deepcopy(rows[0])
            elif change == 'cap':
                for sample in rows[-1]['samples']: sample['wall_seconds'] = 1
            else: rows[0]['samples'][0]['replay_count' if change == 'wrong_replays' else 'cuda_event_seconds'] = {'zero':0,'nan':float('nan'),'wrong_replays':1}[change]
            with self.subTest(change=change),self.assertRaises(ValueError): report.calibration(rows)

    def test_primary_empty_six_rows_and_complete_twenty_four_periods(self):
        primary,periods,contrasts,decisions = report.paired_rows(self.plan,{})
        self.assertEqual((len(primary),len(periods),len(contrasts),len(decisions)),(6,0,0,1))
        self.assertTrue(all(r['complete'] is False for r in primary));self.assertFalse(decisions[0]['eligible'])
        primary,periods,_,decisions = report.paired_rows(self.plan,grid(self.plan))
        self.assertEqual((len(primary),len(periods)),(6,24))
        self.assertTrue(all(p['unit_admitted'] for p in periods));self.assertTrue(decisions[0]['eligible'])
        for row in primary:
            self.assertAlmostEqual(row['wall_ratio_B_over_A'],1.10)
            self.assertAlmostEqual(row['cuda_ratio_B_over_A'],1.10)
            self.assertAlmostEqual(row['gross_energy_saving_fraction'],.1)
            self.assertGreater(row['sensitivity_energy_saving_lower_fraction'],.015)

    def test_energy_estimator_is_sum_joules_over_sum_rows_and_boundary_sensitivity(self):
        record = timing_record(self.plan)
        for i,period in enumerate(record['periods']):
            if period['backend'] == 'A':
                period['energy_closing']['energy_mj'] = period['energy_opening']['energy_mj'] + (1000000 if i == 0 else 2000000)
                period['energy'] = report.ec.validate_pair(period['energy_opening'],period['energy_closing'],
                    period['work_start_ns'],period['work_end_ns'],expected_rows=period['normalized_rows'])
        primary,_,_,_ = report.paired_rows(self.plan,{('timing',1,7301):record})
        row = primary[0];a = [p for p in record['periods'] if p['backend'] == 'A'];b = [p for p in record['periods'] if p['backend'] == 'B']
        lower = sum(p['energy']['sensitivity']['work_energy_lower_j'] for p in a)/sum(p['normalized_rows'] for p in a)
        upper = sum(p['energy']['sensitivity']['work_energy_upper_j'] for p in b)/sum(p['normalized_rows'] for p in b)
        self.assertAlmostEqual(row['sensitivity_energy_saving_lower_fraction'],1-upper/lower)
        self.assertAlmostEqual(row['A_gross_gpu_j_per_row'],3000/sum(p['normalized_rows'] for p in a))

    def test_each_seed_wall_event_and_energy_floor_are_independent(self):
        for metric in ('wall','event','energy'):
            records = grid(self.plan)
            record = records['timing',1,7306]
            for period in record['periods']:
                if period['backend'] != 'B': continue
                if metric == 'energy':
                    period['energy_closing']['energy_mj'] = period['energy_opening']['energy_mj']+1000000
                    period['energy'] = report.ec.validate_pair(period['energy_opening'],period['energy_closing'],
                        period['work_start_ns'],period['work_end_ns'],expected_rows=period['normalized_rows'])
                elif metric == 'event': period['cuda_event_seconds'] = 32/.994
                else:
                    period['wall_seconds'] = 36/.994
                    add_energy(period,period['index'],'B')
            _,_,_,decision = report.paired_rows(self.plan,records)
            with self.subTest(metric=metric): self.assertFalse(decision[0]['eligible'])

    def test_missing_seed_and_zero_lower_bound_never_yield_decision(self):
        records = grid(self.plan);del records['timing',1,7303]
        primary,periods,_,decision = report.paired_rows(self.plan,records)
        self.assertEqual((sum(r['complete'] for r in primary),len(periods)),(5,20));self.assertFalse(decision[0]['eligible'])
        record = timing_record(self.plan)
        for p in record['periods']:
            p['energy_closing']['energy_mj'] = p['energy_opening']['energy_mj']+1
            p['energy'] = report.ec.validate_pair(p['energy_opening'],p['energy_closing'],p['work_start_ns'],p['work_end_ns'],expected_rows=p['normalized_rows'])
        primary,_,_,_ = report.paired_rows(self.plan,{('timing',1,7301):record})
        self.assertFalse(primary[0]['sensitivity_evaluable']);self.assertIsNone(primary[0]['sensitivity_energy_saving_lower_fraction'])

    def test_energy_raw_counter_timestamp_process_and_resource_boundary_tamper_refuse(self):
        base = timing_record(self.plan)['periods'][0]
        self.assertTrue(report.energy_observation(base)[1])
        for change in ('field','value','timestamp','computed','external','query','workclock'):
            p = copy.deepcopy(base)
            if change == 'field': p['energy_opening']['field_id'] = 84
            elif change == 'value': p['energy_closing']['energy_mj'] += 1
            elif change == 'timestamp': p['energy_closing']['timestamp_us'] += 100000
            elif change == 'computed': p['energy']['delta_mj'] += 1
            elif change == 'external': p['resource_after']['processes']['rows'].append({'pid':98765})
            elif change == 'query': p['resource_after']['query_start_ns'] = p['work_end_ns']
            else: p['work_clock'] = 'wallclock'
            with self.subTest(change=change),self.assertRaises(ValueError): report.energy_observation(p)

    def test_scientific_candidate_four_reset_eight_full_exactness_and_headroom(self):
        record = timing_record(self.plan)
        self.assertTrue(report.scientific_record(self.plan,record,manifest_fixture())['energy_complete'])
        for change in ('candidate8','reset4','headroom','graph','exactness','artifact'):
            r = copy.deepcopy(record)
            if change == 'candidate8': r['compiled_codegen']['candidate']['num_warps'] = 8
            elif change == 'reset4': r['compiled_codegen']['reset']['num_warps'] = 4
            elif change == 'headroom': r['resources']['after_all_capture']['free_bytes'] = 0
            elif change == 'graph': r['graphs']['A-p1']['nodes'][1] = r['graphs']['A-p1']['nodes'][0]
            elif change == 'exactness': r['periods'][0]['validation']['backend_results']['B']['normalized_output_mismatches'][0] = 1
            else: r['compiled_artifacts'].clear()
            with self.subTest(change=change),self.assertRaises(ValueError): report.scientific_record(self.plan,r,manifest_fixture())

    def test_inconclusive_retains_observed_completed_work_without_primary_admission(self):
        record = timing_record(self.plan)
        record.update(status='energy_inconclusive',gate_passed=False,energy_admitted=False,inconclusive_reason='CPU fixture')
        record['periods'] = record['periods'][:1]
        primary,periods,_,decision = report.paired_rows(self.plan,{('timing',1,7301):record})
        self.assertEqual(len(periods),1);self.assertFalse(periods[0]['unit_admitted']);self.assertFalse(primary[0]['complete'])
        work = report.observed_work({('timing',1,7301):record})
        self.assertEqual(work[0]['completed_bursts'],2);self.assertEqual(work[0]['known_completed_graph_replays'],16)
        self.assertFalse(decision[0]['eligible'])

    def test_reader_refuses_escape_symlink_and_historical_config_relocates(self):
        with tempfile.TemporaryDirectory(prefix='energy-reader-CPU-') as temp:
            root = Path(temp).resolve();reader = report.Reader(root)
            file = root/'input';file.write_bytes(b'CPU')
            self.assertEqual(reader.read('input'),b'CPU')
            for p in (root/'../escape',root.parent/'outside'):
                with self.assertRaises(ValueError): reader.read(p)
            (root/'link').symlink_to(root,target_is_directory=True)
            with self.assertRaises(ValueError): reader.read(root/'link/input')
            _,config,_,_,_ = cf.fixture(root,'pilot')
            for name,value in config['local'].items():
                if value is not None: config['local'][name] = '/unavailable/historical/checkout/'+name
            self.assertEqual(report.audit_config(config),config)
            config['runtime_environment']['LD_LIBRARY_PATH'] += ':/stubs'
            with self.assertRaises(ValueError): report.audit_config(config)

    def test_actual_public_parent_raw_inventory_is_checked_without_git(self):
        # Read-only public predecessor evidence. Injecting its metadata into an
        # in-memory plan is a CPU test, never activation of the new experiment.
        plan = copy.deepcopy(self.plan);reg = plan['registration'];root = report.ROOT
        raw = {n:(root/reg[key]).read_bytes() for n,key in (
            ('summary','prior_pipeline_summary_path'),('primary','prior_pipeline_primary_path'),
            ('report','prior_pipeline_report_path'),('review','prior_pipeline_final_review_path'),
            ('reporter','prior_pipeline_reporter_path'))}
        summary,review = report.strict_json(raw['summary']),report.strict_json(raw['review'])
        for name,key in (('summary','prior_pipeline_summary_sha256'),('primary','prior_pipeline_primary_sha256'),
                         ('report','prior_pipeline_report_sha256'),('review','prior_pipeline_final_review_sha256'),
                         ('reporter','prior_pipeline_reporter_sha256')):reg[key] = sha(raw[name])
        reg.update(prior_pipeline_publication_revision=review['data_revision'],prior_pipeline_data_revision=review['data_revision'],
            prior_pipeline_controller_revision=summary['source']['qualification_revision'],
            prior_pipeline_pin_sha256=summary['source']['pipeline_pin_sha256'],
            prior_pipeline_controller_sha256=sha(canonical(summary['source']['controller'])),
            prior_pipeline_source_summary_sha256=sha(canonical(summary['source'])),
            prior_pipeline_timing_pin_sha256=sha((root/'results/four-physical-c-buffer-pipeline/TIMING_PIN.json').read_bytes()))
        with mock.patch.object(report.k,'_git_blob',side_effect=AssertionError('Offline report cannot invoke Git')), \
                mock.patch('subprocess.run',side_effect=AssertionError('No subprocess')):
            checked = report.prior_pipeline_inputs(report.Reader(root),plan)
            self.assertEqual(checked['gate']['summary_sha256'],reg['prior_pipeline_summary_sha256'])
            reg['prior_pipeline_p1_gate'] = json.loads(json.dumps(checked['gate']['p1_seed_ratios']))
            declared = report.prior_pipeline_inputs(report.Reader(root),plan)
            self.assertEqual(declared['gate']['p1_seed_ratios'],checked['gate']['p1_seed_ratios'])
            reader = report.Reader(root);original = reader.read
            target = 'experiments/four-physical-c-buffer-pipeline/plan.json'
            def tampered(path):
                data = original(path)
                return data+b'CPU-only tamper' if Path(path) == Path(target) else data
            with mock.patch.object(reader,'read',side_effect=tampered),self.assertRaisesRegex(ValueError,'declared input differs'):
                report.prior_pipeline_inputs(reader,plan)

    def test_portable_closed_transport_exact_config_and_archive_bytes_are_bound(self):
        """Private fabricated public snapshot; only the scientific audit is stubbed."""
        with tempfile.TemporaryDirectory(prefix='energy-public-transport-CPU-') as temporary:
            root = Path(temporary).resolve()
            plan,config,_,_,_ = cf.fixture(root,'pilot')
            for name,value in config['local'].items():
                if value is not None: config['local'][name] = '/historical/old-checkout/'+name
            raw_config = canonical(config)
            stage = root/'transport/pilot';stage.mkdir(parents=True)
            config_path = stage/'campaign-config.json';config_path.write_bytes(raw_config)
            controller = {'experiments/current-four-energy-p1/campaign.py':'f'*64}
            raw_inputs = {n:('CPU-only '+n).encode() for n in (*report.c.EVIDENCE_NAMES,'source_identity')}
            pin = dict(qualification_revision='2'*40,controller=controller)
            proof = {'CPU_ONLY_SYNTHETIC':True}
            binding = dict(schema_version=1,stage='pilot',study_id=plan['study_id'],config_sha256=sha(raw_config),
                plan_sha256='b'*64,qualification_revision=pin['qualification_revision'],controller=controller,
                dependency_controller={},source_files={},input_sha256={n:sha(v) for n,v in raw_inputs.items()},
                public_proof=proof,coordinator_sha256=controller['experiments/current-four-energy-p1/campaign.py'],timing=None)
            binding['binding_sha256'] = sha(canonical(binding))
            (stage/'binding.json').write_bytes(canonical(binding))
            job = ('pilot',None,7300)
            files = cf.unit_files(plan,config,binding,job)
            record = report.strict_json(files['record.json']);transport = report.strict_json(files['transport.json'])
            transport.update(started_unix=datetime.fromisoformat(record['started_utc']).timestamp()-1,
                             finished_unix=datetime.fromisoformat(record['supervisor_closed_utc']).timestamp()+1)
            files['transport.json'] = canonical(transport)
            attempt = stage/'attempts/CPU-ONLY-ATTEMPT';attempt.mkdir(parents=True)
            originals = {'request.json':canonical(report.c.request_for(plan,config,binding,*job)),
                         'ssh.json':canonical(dict(returncode=0,timed_out=False)),
                         'ssh.stdout.tar.gz':cf.archive(files),'ssh.stderr':b'CPU-only stderr'}
            for name,data in originals.items():(attempt/name).write_bytes(data)
            for name,data in files.items():
                target = attempt/'downloaded'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            canonical_dir = root/'collected/pilot/records';canonical_dir.mkdir(parents=True)
            (canonical_dir/(report.c.key(*job)+'.json')).write_bytes(files['record.json'])
            receipt = dict(phase='accepted',attempt=attempt.name,binding_sha256=binding['binding_sha256'],
                mode=job[0],pool=job[1],seed=job[2],cli_returncode=0,outcome='qualified',
                files_sha256={n:sha(v) for n,v in files.items()},transport_sha256={n:sha(v) for n,v in originals.items()})
            (attempt/'receipt.json').write_bytes(canonical(receipt))
            inputs = dict(pin=pin,objects={'source_pin':{'controller':{}}},source_files={},plan_sha256='b'*64,
                          raw=raw_inputs,public_proof=proof,manifest={})
            with mock.patch.object(report,'scientific_record',return_value={'scientific_passed':False,'CPU_ONLY_STUB':True}), \
                    mock.patch('subprocess.run',side_effect=AssertionError('No subprocess')):
                summary,records = report.audit_stage(report.Reader(root),plan,inputs,stage,config_path,canonical_dir,'pilot')
                self.assertEqual(summary['state'],'complete');self.assertEqual(len(records),1)
                config_path.write_bytes(raw_config+b'\n')
                with self.assertRaisesRegex(ValueError,'binding/config digest'):
                    report.audit_stage(report.Reader(root),plan,inputs,stage,config_path,canonical_dir,'pilot')
                config_path.write_bytes(raw_config)
                (attempt/'downloaded/record.json').write_bytes(files['record.json']+b'\n')
                with self.assertRaisesRegex(ValueError,'Extracted archive bytes'):
                    report.audit_stage(report.Reader(root),plan,inputs,stage,config_path,canonical_dir,'pilot')

    def test_pilot_support_work_is_numerically_and_mechanically_audited(self):
        record = pilot_record(self.plan)
        audit = report.scientific_record(self.plan,record,manifest_fixture())
        self.assertEqual(audit['exactness_observations'],22)
        for change in ('counts','timestamp','support_exact'):
            r = copy.deepcopy(record);support = r['counter_support_qualification']
            if change == 'counts':support['norm_calls'] -= 1
            elif change == 'timestamp':support['closing']['timestamp_us'] = support['opening']['timestamp_us']
            else:support['post_validation']['backend_results']['A']['updated_residual_mismatches'][0] = 1
            with self.subTest(change=change),self.assertRaises(ValueError):report.scientific_record(self.plan,r,manifest_fixture())

    def test_build_complete_and_inconclusive_counts_and_pause_resume_are_separate(self):
        plan = copy.deepcopy(self.plan);plan['registered'] = True
        records = grid(plan);pilot = pilot_record(plan)
        inputs = dict(pin=dict(qualification_revision='1'*40,controller={}),raw=dict(pipeline_pin=b'CPU pin',build_manifest=b'CPU manifest'),
            plan_sha256='b'*64,public_proof=dict(eligibility_sha256='c'*64),prior_pipeline=dict(gate={'CPU_ONLY_SYNTHETIC':True}))
        scenario = {'mode':'complete'}
        def audit(_reader,_plan,_inputs,_stage,_config,_canonical,name):
            if name == 'pilot':return dict(state='complete',accepted_units=1,successful_units=1,planned_units=1,attempts=[]),{('pilot',None,7300):pilot}
            selected = records
            state = 'complete'
            if scenario['mode'] == 'inconclusive':
                record = copy.deepcopy(records['timing',1,7301]);record.update(status='energy_inconclusive',gate_passed=False,energy_admitted=False,inconclusive_reason='CPU only')
                record['periods'] = record['periods'][:1];selected = {('timing',1,7301):record};state='energy_inconclusive'
            elif scenario['mode'] == 'pending':selected={};state='collecting'
            return dict(state=state,accepted_units=len(selected),successful_units=sum(r['gate_passed'] for r in selected.values()),planned_units=6,attempts=[]),selected
        with tempfile.TemporaryDirectory(prefix='energy-build-CPU-') as temporary, \
                mock.patch.object(report,'source_inputs',return_value=(plan,inputs)), \
                mock.patch.object(report,'audit_stage',side_effect=audit), \
                mock.patch.object(report.c,'atomic',side_effect=AssertionError('Pure builder cannot publish a CPU fixture')):
            root = Path(temporary).resolve()
            complete,outputs = report.build(root)
            self.assertEqual((complete['dataset_state'],complete['successful_timing_units'],complete['observed_admitted_periods']),('complete',6,24))
            self.assertEqual(complete['known_completed_replay_work']['completed_bursts'],66)
            self.assertTrue(complete['recommendations'][0]['eligible'])
            self.assertIn('energy-endpoints.csv',outputs);self.assertFalse((root/report.RESULT).exists())
            scenario['mode']='inconclusive';stopped,_ = report.build(root)
            self.assertEqual((stopped['dataset_state'],stopped['observed_periods'],stopped['observed_admitted_periods']),('energy_inconclusive',1,0))
            self.assertEqual(stopped['known_completed_replay_work']['completed_bursts'],20)
            self.assertFalse(stopped['recommendations'][0]['eligible'])
            scenario['mode']='pending';marker=root/report.RESULT/'transport/PAUSED';marker.parent.mkdir(parents=True);marker.write_text('CPU pause marker')
            paused,_ = report.build(root);self.assertEqual(paused['dataset_state'],'paused')
            marker.unlink();preserved,_ = report.build(root,preserved_state='paused');self.assertEqual(preserved['dataset_state'],'paused')
            resumed,_ = report.build(root);self.assertEqual(resumed['dataset_state'],'collecting')


if __name__ == '__main__':
    unittest.main(verbosity=2)
