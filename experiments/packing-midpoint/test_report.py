"""CPU-only tests for the independent offline pipeline reporter.

Every record below is fabricated in memory. It is not a CUDA execution, a
qualification, a timing measurement, or publication evidence. No repository
scientific result is created or modified, and no Git/SSH/runtime is invoked.

Run with: python3 -B experiments/four-two-packing-pipeline/test_report.py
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
    for index, (backend, pool) in enumerate((b, p) for b in ("A", "B") for p in (1, 64, 1152)):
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


def period_fixture(pool, seed, index, backend, source_hashes, *, size=2048, wall_gain=1.10, cuda_gain=1.10):
    bursts = 2
    wall = 36.0 / (wall_gain if backend == "B" else 1)
    event = 32.0 / (cuda_gain if backend == "B" else 1)
    begin = 1000.0 + index * 50
    calls = bursts * 8 * 1152
    rows = calls * size
    validation = validation_fixture(pool, source_hashes)
    return dict(rows=size,index=index, backend=backend, pool=pool, replay_bursts=bursts,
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


def timing_record(plan, pool=1, seed=8001, *, wall_gain=1.10, cuda_gain=1.10):
    source_hashes = {name: sha(("synthetic " + name + " " + str(seed)).encode())
                     for name in ("src_x", "src_r", "weight")}
    order = report.rows_contract.period_order(plan["row_factorial"],seed)
    periods = [period_fixture(pool, seed, index, backend, source_hashes,
                              wall_gain=wall_gain, cuda_gain=cuda_gain,size=size)
               for index,(size,backend) in enumerate(order)]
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
                  reset_qualification={str(rows):dict(x_bit_mismatches=0,residual_bit_mismatches=0) for rows in (1024,2048)},
                  prefix_alias_qualification=[dict(rows=rows,slots_per_backend=1152,views_checked=4608,prefix_base_and_storage_match=True) for rows in (1024,2048)],
                  resources=dict(before_allocation=dict(free_bytes=82 * (1 << 30)),
                                 after_all_capture=dict(free_bytes=5 * (1 << 30)),
                                 after_complete=dict(free_bytes=5 * (1 << 30)),
                                 max_recorded_allocator_peak_bytes=74 * (1 << 30)),
                  graphs={backend+"-m"+str(rows)+"-p"+str(pool):graph_fixture(10000 if backend=="B" else 0) for rows in (1024,2048) for backend in "AB"},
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
    for label in ("reset_m1024", "reset_m2048", "candidate", "packing_four"):
        if label == "candidate":
            metadata = copy.deepcopy(plan["registration"]["qualified_candidate_codegen"])
            artifacts = metadata["artifact_sha256"]
            cubin = artifacts["cubin"]
        elif label == "packing_four":
            metadata = copy.deepcopy(plan["registration"]["packing_A"]["qualified_candidate_codegen"])
            artifacts = metadata["artifact_sha256"];cubin=artifacts["cubin"]
        else:
            cubin = "952f66b8c4627750e50d29c347ab49728e1e34f9398a101551891493f402375b" if label=="reset_m2048" else sha(b"synthetic prefix reset cubin metadata")
            artifacts = dict(cubin=cubin, ptx=sha(b"synthetic reset PTX metadata"))
            metadata = dict(artifact_sha256=artifacts, num_warps=8, n_regs=37, n_spills=0)
        record["compiled_codegen"][label] = metadata
        for kind, digest in artifacts.items():
            name = label + "-" + cubin + "-" + digest + "." + kind
            record["compiled_artifacts"][name] = dict(path="/synthetic/record-artifacts/" + name, sha256=digest)
    return record


def manifest_fixture():
    return dict(gpu=dict(uuid="GPU-CPU-ONLY-SYNTHETIC", name="CPU-only fabricated H100 label", driver="550.144.03"),
                software=dict(torch="2.14.0+cu126", torch_cuda="12.6", python="3.12.16", triton="3.7.0"),
                runtime_driver_file=dict(resolved_path="/synthetic/libcuda.so.550", sha256=sha(b"synthetic driver metadata"),
                                         size_bytes=123456))


def grid(plan, **kwargs):
    return {("timing", pool, seed): timing_record(plan, pool, seed, **kwargs)
            for pool in plan["tensor"]["pool_sizes"] for seed in plan["timing"]["heldout_seeds"]}


class PairedReportCPU(unittest.TestCase):
    def setUp(self):self.plan=plan_fixture()
    def test_full_synthetic_evidence_and_full_validation_on_small_rows(self):
        record=timing_record(self.plan,pool=64)
        audit=report.scientific_record(self.plan,record,manifest_fixture())
        self.assertTrue(audit['scientific_passed']);self.assertEqual(audit['exactness_observations'],16)
        small=next(p for p in record['periods'] if p['rows']==1024)
        self.assertEqual(small['pre_validation']['element_comparisons'],4*64*2048*4096)
    def test_all_units_have_separate_sizes_and_interaction(self):
        primary,periods,contrasts,recs=report.paired_rows(self.plan,grid(self.plan))
        self.assertEqual((len(primary),len(periods),len(recs)),(36,144,6))
        self.assertTrue(all(r['complete'] for r in primary))
        self.assertTrue(all(r['eligible'] for r in recs))
        for r in report.interactions(primary):
            self.assertAlmostEqual(r['wall_ratio_small_over_large'],1.)
            self.assertAlmostEqual(r['cuda_ratio_small_over_large'],1.)
    def test_small_size_failure_does_not_become_large_size_failure(self):
        records=grid(self.plan)
        for p in records['timing',64,8006]['periods']:
            if p['rows']==1024 and p['backend']=='B':p['wall_seconds']=36./1.04
        primary,_,_,recs=report.paired_rows(self.plan,records)
        indexed={(r['rows'],r['pool']):r for r in recs}
        self.assertFalse(indexed[1024,64]['eligible']);self.assertTrue(indexed[2048,64]['eligible'])
        r=next(r for r in report.interactions(primary) if r['pool']==64 and r['seed']==8006)
        self.assertAlmostEqual(r['wall_ratio_small_over_large'],1.04/1.10)
    def test_partial_grid_never_admits_decision(self):
        records=grid(self.plan);del records['timing',1152,8004]
        primary,periods,_,recs=report.paired_rows(self.plan,records)
        self.assertEqual(sum(r['complete'] for r in primary),34);self.assertEqual(len(periods),136)
        self.assertTrue(all(not r['eligible'] for r in recs if r['pool']==1152))
    def test_bad_prefix_alias_reset_and_work_are_rejected(self):
        for kind in ('alias','reset','codegen','rows','tail_validation','source','graph','event_sum'):
            record=timing_record(self.plan)
            if kind=='alias':record['prefix_alias_qualification'][0]['prefix_base_and_storage_match']=False
            elif kind=='reset':record['reset_qualification']['1024']['x_bit_mismatches']=1
            elif kind=='codegen':record['compiled_codegen']['reset_m2048']['artifact_sha256']['cubin']='0'*64
            elif kind=='rows':record['periods'][0]['normalized_rows']*=4
            elif kind=='tail_validation':record['periods'][0]['validation']['element_comparisons']//=4
            elif kind=='source':record['periods'][0]['validation']['source_hashes']['src_r']='0'*64
            elif kind=='graph':record['graphs']['A-m1024-p1']['edges_by_node_index'][-1]=[0,2303]
            else:record['periods'][0]['bursts'][0]['cuda_event_seconds']+=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):report.scientific_record(self.plan,record,manifest_fixture())
    def test_unsafe_json_and_unavailable_telemetry(self):
        for text in ('{"x":1,"x":2}','{"x":NaN}','{"x":1e999}'):
            with self.assertRaises(ValueError):report.strict_json(text)
        records=grid(self.plan)
        for p in records['timing',64,8006]['periods']:
            if p['rows']==1024:p['telemetry']=dict(status='unavailable',reason='CPU fixture',coverage_complete=False)
        _,_,_,recs=report.paired_rows(self.plan,records)
        by_key={(r['rows'],r['pool']):r for r in recs}
        self.assertFalse(by_key[1024,64]['eligible']);self.assertTrue(by_key[2048,64]['eligible'])

if __name__=='__main__':unittest.main()
