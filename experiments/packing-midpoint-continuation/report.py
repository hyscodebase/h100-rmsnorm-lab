"""Offline audit of preserved pipeline evidence; never launches subprocesses/GPU.

Public layout: transport/{pilot,timing}/{binding.json,campaign-config.json,
attempts/*}, collected/{pilot,timing}/records/*.json. Historical config.local
paths are metadata only. All file reads use explicit checkout-relative roots.
Local source bytes are compared with external pins; this script does not repeat
Git-object publication checks or execute the source/build/runtime qualification.
"""
import argparse
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import re
import statistics

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/packing-midpoint'))
import continuation_contract as cc
import campaign as c
import protocol as k
import graph_metadata as gm
import contract as rows_contract

ROOT = Path(__file__).resolve().parents[2]
RESULT = Path('results/packing-midpoint-continuation')
SOURCE = Path('results/packing-midpoint')
PRIOR = Path('results/current-two-physical-qualification')
GIB = 1 << 30
ELEMENTS = 2048 * 4096


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(data):
    def pairs(items):
        value = {}
        for name, item in items:
            require(name not in value, 'Duplicate JSON key: ' + name)
            value[name] = item
        return value
    def constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    def floating(value):
        result = float(value)
        require(math.isfinite(result), 'Nonfinite JSON exponent: ' + value)
        return result
    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant, parse_float=floating)


def finite(value, *, positive=False):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (not positive or value > 0))


def hex_value(value, size=64):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{%d}' % size, value) is not None


class Reader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.inventory = {}

    def path(self, path):
        path = Path(path)
        require('..' not in path.parts, 'Parent traversal in evidence path: ' + str(path))
        path = path if path.is_absolute() else self.root / path
        require(path.is_relative_to(self.root), 'Evidence path outside checkout: ' + str(path))
        for ancestor in (path, *path.parents):
            if ancestor == self.root:
                break
            require(not ancestor.is_symlink(), 'Symlink evidence is unsupported: ' + str(ancestor))
        return path

    def read(self, path):
        path = self.path(path)
        require(path.is_file() and path.stat().st_size <= c.MAX_ARCHIVE, 'Missing/oversized regular evidence: ' + str(path))
        data = path.read_bytes()
        self.inventory[path.relative_to(self.root).as_posix()] = k.sha(data)
        return data

    def json(self, path):
        return strict_json(self.read(path))


def calibration(conditions):
    return rows_contract.calibrate(conditions)


def source_inputs(reader, result=SOURCE):
    plan_bytes = reader.read('experiments/packing-midpoint/plan.json')
    plan = strict_json(plan_bytes)
    k.require_registered(plan)
    import parent_evidence
    parent_evidence.check(reader.root, plan['row_factorial']['registration']['preceding_row_size_study'], read=reader.read)
    parent_path=plan['row_factorial']['registration']['prior_direct_comparison']
    require(k.sha(reader.read(parent_path))==plan['row_factorial']['registration']['prior_direct_summary_sha256'],'Completed direct parent summary changed')
    paths = dict(pipeline_pin=result/'PIPELINE_PIN.json', source_pin=PRIOR/'SOURCE_PIN.json',
                 build_manifest=PRIOR/'BUILD_MANIFEST.json', source_identity=PRIOR/'SOURCE_IDENTITY.json',
                 ablation_summary=PRIOR/'summary.json', matched_audit=PRIOR/'MATCHED_PREDECESSOR.json')
    raw = {name: reader.read(path) for name,path in paths.items()}
    objects = {name: strict_json(data) for name,data in raw.items()}
    pin, prior, reg = objects['pipeline_pin'], objects['source_pin'], plan['registration']
    require(pin.get('schema_version') == 1 and pin.get('study_id') == plan['study_id']
            and hex_value(pin.get('qualification_revision'),40)
            and pin.get('plan_sha256') == k.sha(plan_bytes)
            and pin.get('prior_ablation_summary_sha256') == reg['prior_ablation_summary_sha256'], 'Pipeline pin identity differs')
    require(set(pin.get('controller', {})) == set(k.CONTROL_NAMES), 'Pipeline controller set differs')
    for name,digest in pin['controller'].items():
        require(k.sha(reader.read(name)) == digest, 'Frozen pipeline source changed: ' + name)
    expected = dict(source_pin=reg['prior_ablation_source_pin_sha256'], build_manifest=reg['prior_ablation_manifest_sha256'],
                    ablation_summary=reg['prior_ablation_summary_sha256'], matched_audit=reg['matched_predecessor_sha256'])
    require(all(k.sha(raw[n]) == digest for n,digest in expected.items()), 'Predecessor evidence hash differs')
    k.validate_positive_ablation_summary(objects['ablation_summary'], reg)
    require(k.sha(reader.read(reg['prior_qualification_report_path'])) == reg['prior_qualification_report_sha256']
            == objects['ablation_summary']['source']['reporter_sha256'], 'Published qualification reporter source differs')
    require(objects['matched_audit'] == objects['ablation_summary']['matched_predecessor']
            and objects['matched_audit'].get('all_matched') is True, 'Positive matched predecessor audit differs')
    for name,digest in prior['controller'].items():
        require(k.sha(reader.read(name)) == digest, 'Predecessor frozen controller changed: ' + name)
    identity = objects['source_identity'].get('source_identity',objects['source_identity'])
    manifest = objects['build_manifest']
    require(prior.get('qualification_revision') == reg['prior_ablation_qualification_revision']
            and k.sha(k.canonical(prior['controller'])) == reg['prior_ablation_controller_sha256']
            and prior['source_identity_sha256'] == k.sha(k.canonical(identity))
            and manifest['source_identity_sha256'] == prior['source_identity_sha256']
            and manifest['extension']['sha256'] == prior['extension_sha256'] == plan['operator']['extension_sha256'], 'Source/build identity differs')
    sources = {name: descriptor['sha256'] for category in ('candidate','fixture_origins')
               for name,descriptor in identity[category]['sources'].items()}
    for name,digest in sources.items():
        require(k.sha(reader.read(name)) == digest, 'Candidate/fixture source changed: ' + name)
    old_plan = reader.json('experiments/current-two-physical-qualification/plan.json')
    old_proof = dict(qualification_revision=prior['qualification_revision'], pin_sha256=k.sha(raw['source_pin']),
        prior_native_summary_sha256=old_plan['registration']['prior_native_summary_sha256'],
        prior_current_summary_sha256=old_plan['registration']['prior_current_summary_sha256'],
        prior_positive_summary_sha256=old_plan['registration']['prior_ablation_summary_sha256'],
        prior_positive_matched_audit_sha256=old_plan['registration']['prior_ablation_matched_audit_sha256'])
    eligibility = k.sha(k.canonical(dict(summary=k.sha(raw['ablation_summary']), matched_audit=k.sha(raw['matched_audit']),
        ablation_pin=k.sha(raw['source_pin']), manifest=k.sha(raw['build_manifest']), extension=manifest['extension']['sha256'],
        pipeline_pin=k.sha(raw['pipeline_pin']), ablation_proof=old_proof)))
    from four_prerequisite import four_evidence
    packing_four = four_evidence(reader.root,reader=reader,publication_check=False)
    require(plan["registration"]["packing_A"] == packing_four["registration"], "Four-packing registered prerequisite differs")
    sources.update(packing_four["source_files"])
    proof = dict(packing_A=packing_four["proof"], plan_sha256=k.sha(k.canonical(plan)), eligibility_sha256=eligibility,
        pipeline_pin_sha256=k.sha(raw['pipeline_pin']), ablation_pin_sha256=k.sha(raw['source_pin']),
        manifest_sha256=k.sha(raw['build_manifest']), extension_sha256=manifest['extension']['sha256'],
        timing_pin_sha256=None, source_identity=identity, manifest=manifest)
    return plan, dict(raw=raw, objects=objects, pin=pin, plan_sha256=k.sha(plan_bytes), public_proof=proof,
                      source_files=sources, manifest=manifest, four_controller=packing_four["controller"])


def timing_input(reader, plan, inputs, result=SOURCE):
    path = result/'TIMING_PIN.json'
    raw, pin = reader.read(path), reader.json(path)
    require(hex_value(pin.get('pilot_publication_revision'),40), 'Invalid pilot publication revision')
    name = pin.get('pilot_record_path')
    require(isinstance(name,str) and name.startswith('results/packing-midpoint/')
            and '..' not in Path(name).parts and not Path(name).is_absolute(), 'Unsafe pilot publication path')
    pilot_bytes = reader.read(name)
    pilot = strict_json(pilot_bytes)
    require(k.sha(pilot_bytes) == pin.get('pilot_record_sha256'), 'Timing pin pilot bytes differ')
    require(pilot.get('public_proof') == pin.get('pilot_public_proof') == inputs['public_proof'], 'Timing pin pilot proof differs')
    require(pilot.get('status') == 'qualified' and pilot.get('gate_passed') is True
            and pilot.get('supervisor_closed') is True and pilot.get('supervisor_returncode') == 0,
            'Timing pin pilot not positively qualified and closed')
    k.validate_completed_record(plan,pilot,mode='pilot',pool=None,seed=8000)
    derived = calibration(pilot['pilot_conditions'])
    require(pin.get('schema_version') == 1 and pin.get('study_id') == plan['study_id']
            and pin.get('state') == 'frozen' and pin.get('plan_sha256') == inputs['plan_sha256']
            and pin.get('eligibility_sha256') == inputs['public_proof']['eligibility_sha256']
            and pin.get('pilot_seed') == 8000 and pin.get('pool_sizes') == plan['tensor']['pool_sizes']
            and pin.get('row_sizes') == [1024,2048] and pin.get('calibration') == derived
            and pin.get('reset_codegen')=={name:pilot['compiled_codegen'][name] for name in ('reset_m1024','reset_m2048')}, 'Timing pin calibration/schema differs')
    return dict(sha256=k.sha(raw), replay_bursts_per_period=derived['replay_bursts_by_rows'], pin=pin,
                pilot_record_sha256=k.sha(pilot_bytes), pilot_publication_revision=pin['pilot_publication_revision']), raw, pilot_bytes


def validation_observation(observed, pool, source_hashes):
    require(isinstance(observed,dict) and all(observed.get(n) is True for n in
        ('active_pool_outputs_bit_exact','reference_outputs_bit_exact','source_hashes_stable','source_pointers_stable')),
        'Unpassed per-check exactness/immutability observation')
    require(observed.get('source_hashes') == source_hashes and observed.get('element_comparisons') == 4*pool*ELEMENTS,
            'Per-check source/comparison count differs')
    require(type(observed.get('comparison_temporary_peak_bytes')) is int
            and 0 <= observed['comparison_temporary_peak_bytes'] <= 64*(1<<20)
            and observed.get('comparison_temporary_limit_bytes') == 64*(1<<20), 'Comparison temporary bound differs')
    hashes = observed.get('reference_output_sha256')
    require(isinstance(hashes,list) and len(hashes) == 2 and all(hex_value(x) for x in hashes), 'Missing fresh-reference hashes')
    require(set(observed.get('backend_results',{})) == {'A','B'}, 'Both implementations must be compared')
    for backend in 'AB':
        result = observed['backend_results'][backend]
        require(result.get('slots_checked') == pool and result.get('first_differences') == [], 'Incomplete/all-slot exactness differs')
        for name in ('normalized_output_mismatches','updated_residual_mismatches'):
            values = result.get(name)
            require(isinstance(values,list) and len(values) == pool and all(type(v) is int and v == 0 for v in values), 'Nonzero/incomplete all-slot mismatches')
    return tuple(hashes)


def telemetry_complete(telemetry, start=None, end=None):
    if (not isinstance(telemetry,dict) or telemetry.get('status') != 'recorded'
            or telemetry.get('interval_seconds') != 1 or telemetry.get('coverage_complete') is not True):
        return False
    samples = telemetry.get('samples')
    if not isinstance(samples,list) or not samples or telemetry.get('sample_count') != len(samples):
        return False
    times = []
    for row in samples:
        if row.get('status') != 'valid' or not finite(row.get('monotonic_seconds')):
            return False
        values = [row.get(n) for n in ('utilization_percent','power_watts','memory_used_bytes','temperature_c')]
        if any(not finite(v) or v < 0 for v in values) or values[0] > 100:
            return False
        times.append(row['monotonic_seconds'])
    if times != sorted(times):
        return False
    if start is not None and end is not None:
        if not (finite(start) and finite(end) and start < end and all(start <= t <= end for t in times)):
            return False
        if times[0]-start > 1.5 or end-times[-1] > 1.5 or any(b-a > 1.5 for a,b in zip(times,times[1:])):
            return False
    return True


def measure_observation(block, expected_bursts, expected_rows):
    require(block.get('replay_bursts') == expected_bursts and block.get('graph_replays') == expected_bursts*8
            and block.get('reset_calls') == expected_bursts*8*1152
            and block.get('norm_calls') == expected_bursts*8*1152, 'Measured block work counters differ')
    bursts = block.get('bursts')
    require(isinstance(bursts,list) and len(bursts) == expected_bursts, 'Per-burst coverage incomplete')
    require(all(row.get('index') == i and row.get('graph_replays') == 8
                and finite(row.get('cuda_event_seconds'),positive=True) for i,row in enumerate(bursts)), 'Per-burst event evidence differs')
    require(finite(block.get('cuda_event_seconds'),positive=True)
            and math.isclose(sum(b['cuda_event_seconds'] for b in bursts),block['cuda_event_seconds'],rel_tol=1e-12,abs_tol=1e-9), 'Summed CUDA-event duration differs')
    require(block.get('rows') == expected_rows and block.get('normalized_rows') == block['norm_calls']*expected_rows
            and block.get('modeled_xr_bytes') == block['norm_calls']*expected_rows*4096*16, 'Actual normalized work differs')
    require(block.get('end_event_constructor_request') == dict(enable_timing=True,blocking=True,interprocess=False), 'Blocking end-event request differs')
    start,end = block.get('period_start_monotonic_seconds'),block.get('period_end_monotonic_seconds')
    require(finite(start) and finite(end) and end > start and finite(block.get('wall_seconds'),positive=True)
            and math.isclose(end-start,block['wall_seconds'],rel_tol=1e-10,abs_tol=1e-8), 'Actual period wall bounds differ')
    previous = start
    for burst in bursts:
        left,right = burst.get('start_monotonic_seconds'),burst.get('end_monotonic_seconds')
        require(finite(left) and finite(right) and previous <= left < right <= end, 'Burst trace falls outside its period')
        previous = right
    require(type(block.get('calling_thread_cpu_ns')) is int and block['calling_thread_cpu_ns'] >= 0
            and type(block.get('process_cpu_ns')) is int and block['process_cpu_ns'] >= 0, 'Missing actual CPU envelope')


def scientific_record(plan, record, manifest):
    """Audit actual raw observations beyond the frozen minimum admission schema."""
    if record.get('status') not in ('qualified','measured'):
        return dict(scientific_passed=False, telemetry_complete=False)
    expected_env = dict(**manifest['gpu'], **{n:manifest['software'][n] for n in ('torch','torch_cuda','python','triton')})
    require(record.get('environment') == expected_env, 'Observed runtime software/GPU differs from manifest')
    for stage in ('after_environment_query','after_extension_load'):
        maps = record.get('runtime_library_maps',{}).get(stage,{})
        libraries = maps.get('libraries',[])
        require(maps.get('status') == 'recorded' and not any('/stubs/' in item.get(n,'') for item in libraries for n in ('mapped_path','resolved_path')), 'Missing/stub runtime maps')
        drivers = [item for item in libraries if Path(item.get('mapped_path','')).name.startswith('libcuda.so')]
        expected = manifest['runtime_driver_file']
        require(len(drivers) == 1 and drivers[0].get('pathname_matches_maps_identity') is True
                and all(drivers[0].get(n) == expected[e] for n,e in
                        (('resolved_path','resolved_path'),('pathname_file_sha256','sha256'),('size_bytes','size_bytes'))), 'Actual mapped driver differs')
    resources = record.get('resources',{})
    require(resources.get('before_allocation',{}).get('free_bytes',0) >= plan['telemetry']['pre_allocation_minimum_free_bytes']
            and resources.get('after_all_capture',{}).get('free_bytes',0) >= plan['telemetry']['post_capture_minimum_free_bytes']
            and record.get('pool_bytes_both_implementations') == 72*GIB, 'Actual fixed-allocation/headroom gate differs')
    reset = record.get('reset_qualification',{})
    require(set(reset)=={'1024','2048'} and all(v.get('x_bit_mismatches')==0 and v.get('residual_bit_mismatches')==0 for v in reset.values()), 'Both per-size reset bit-copies must qualify')
    require(record.get('prefix_alias_qualification')==[dict(rows=rows,slots_per_backend=1152,views_checked=4608,prefix_base_and_storage_match=True) for rows in (1024,2048)],'Prefix/full alias relationship not qualified')
    codegen = record.get('compiled_codegen',{})
    candidate = codegen.get('candidate',{})
    expected = k.validate_codegen_identity(plan['registration']['qualified_candidate_codegen'])
    actual = dict(num_warps=candidate.get('num_warps'),n_regs=candidate.get('n_regs'),n_spills=candidate.get('n_spills'),
                  artifact_sha256={name:candidate.get('artifact_sha256',{}).get(name) for name in ('ptx','cubin')})
    require(actual == expected, 'Candidate compiled identity/resources differ')
    require(all(codegen.get('reset_m'+str(rows),{}).get('num_warps')==8 for rows in (1024,2048)), 'Both resets must use eight warps')
    require(codegen.get('reset_m2048',{}).get('artifact_sha256',{}).get('cubin')=='952f66b8c4627750e50d29c347ab49728e1e34f9398a101551891493f402375b','Historical full reset cubin changed')
    require(set(codegen) == {'reset_m1024','reset_m2048','candidate','packing_four'}, 'Missing reset/two/four code generation metadata')
    four=codegen['packing_four']
    actual_four=dict(num_warps=four.get('num_warps'),n_regs=four.get('n_regs'),n_spills=four.get('n_spills'),artifact_sha256={n:four.get('artifact_sha256',{}).get(n) for n in ('ptx','cubin')})
    require(actual_four == plan['registration']['packing_A']['qualified_candidate_codegen'], 'Four-packing compiled identity/resources differ')
    for label,metadata in codegen.items():
        for kind,digest in metadata.get('artifact_sha256',{}).items():
            require(hex_value(digest) and any(name.startswith(label+'-') and name.endswith('.'+kind)
                    and descriptor.get('sha256') == digest for name,descriptor in record.get('compiled_artifacts',{}).items()), 'Codegen metadata lacks retained artifact: '+label+'/'+kind)
    pools = plan['tensor']['pool_sizes'] if record['mode'] == 'pilot' else [record['pool']]
    require(set(record.get('graphs',{})) == {b+'-m'+str(rows)+'-p'+str(p) for b in 'AB' for rows in (1024,2048) for p in pools}, 'Graph condition coverage differs')
    for pool,rows in ((p,m) for p in pools for m in (1024,2048)):
        fingerprints = []
        for backend in 'AB':
            graph = record['graphs'][backend+'-m'+str(rows)+'-p'+str(pool)]
            nodes = graph['nodes']
            edges = [[nodes[a],nodes[b]] for a,b in graph['edges_by_node_index']]
            rebuilt = gm.validate_snapshot(nodes,graph['node_types'],edges)
            require(graph.get('status') == 'validated' and all(graph.get(n) == rebuilt[n] for n in
                ('node_count','edge_count','kernel_node_count','single_serial_chain','canonical_geometry_sha256')),
                'Actual graph topology/fingerprint differs')
            require(all(row.get('status') == 0 for row in graph.get('api_calls',[]))
                    and graph.get('node_type_query_statuses') == [0]*2304, 'Graph API status is incomplete/failed')
            fingerprints.append(rebuilt['canonical_geometry_sha256'])
        require(len(set(fingerprints)) == 1, 'Backend graph geometries differ')
    sources = record.get('immutable_source_hashes')
    require(isinstance(sources,dict) and set(sources) == {'src_x','src_r','weight'} and all(hex_value(v) for v in sources.values()), 'Missing immutable source hashes')
    checks, references = 0, set()
    if record['mode'] == 'pilot':
        require(record.get('performance_collection') is False, 'Pilot is not held-out performance collection')
        for condition in record['pilot_conditions']:
            before = condition.get('pre_validation',[])
            require(len(before) == 5, 'Pilot pre-validation coverage incomplete')
            for observed in before + [sample.get('validation') for sample in condition['samples']]:
                references.add(validation_observation(observed,condition['pool'],sources)); checks += 1
            for sample in condition['samples']:
                measure_observation(sample,1,condition["rows"])
        derived = calibration(record['pilot_conditions'])
        require(record.get('calibration') == derived, 'Recorded pilot calibration differs from raw samples')
    else:
        for period in record['periods']:
            for observed in (period.get('pre_validation'),period.get('validation')):
                references.add(validation_observation(observed,record['pool'],sources)); checks += 1
            measure_observation(period,period['replay_bursts'],period['rows'])
        samples = [s for period in record['periods'] for s in period.get('telemetry',{}).get('samples',[])]
        require(record.get('telemetry',{}).get('samples',[]) == samples, 'Aggregate NVML samples differ from measured-period samples')
    require(len(references) == 1, 'Fresh C reference outputs changed within this seed/unit')
    complete = (record['mode'] == 'timing' and telemetry_complete(record.get('telemetry')) and all(
        telemetry_complete(p.get('telemetry'),p.get('period_start_monotonic_seconds'),p.get('period_end_monotonic_seconds')) for p in record['periods']))
    return dict(scientific_passed=True, telemetry_complete=complete, exactness_observations=checks,
                reference_outputs_sha256=list(next(iter(references))), post_capture_free_bytes=resources['after_all_capture']['free_bytes'])


def audit_stage(reader, plan, inputs, stage_dir, config_path, canonical_dir, stage, expected_jobs=None):
    expected_jobs=c.jobs(plan,stage) if expected_jobs is None else expected_jobs
    require(all(job in c.jobs(plan,stage) for job in expected_jobs) and len(set(expected_jobs))==len(expected_jobs),"Unregistered or duplicate continuation jobs")
    stage_dir, canonical_dir = reader.path(stage_dir), reader.path(canonical_dir)
    attempts = stage_dir/'attempts'
    if not (stage_dir/'binding.json').exists():
        require(not attempts.exists() or not any(attempts.iterdir()), 'Attempts without immutable stage binding')
        require(not canonical_dir.exists() or not any(canonical_dir.iterdir()), 'Canonical records without stage binding')
        return dict(state='pending',accepted_units=0,successful_units=0,planned_units=len(expected_jobs),attempts=[]), {}
    binding, config_bytes = reader.json(stage_dir/'binding.json'), reader.read(config_path)
    config = strict_json(config_bytes)
    require(config.get('reviewed') is True and config.get('host') == c.HOST
            and config.get('runtime_environment') == c.expected_environment(config['remote']), 'Unreviewed/different runtime config')
    for name,value in config['remote'].items():
        if value is not None:
            c.remote_path(value,name)
    unsigned = {n:v for n,v in binding.items() if n != 'binding_sha256'}
    require(binding.get('binding_sha256') == k.sha(k.canonical(unsigned))
            and binding.get('config_sha256') == k.sha(config_bytes)
            and binding.get('stage') == stage and binding.get('study_id') == plan['study_id'], 'Stage binding/config digest differs')
    require(binding.get('qualification_revision') == inputs['pin']['qualification_revision']
            and binding.get('controller') == inputs['pin']['controller']
            and binding.get('dependency_controller') == (inputs['objects']['source_pin']['controller'] | inputs['four_controller'])
            and binding.get('source_files') == inputs['source_files']
            and binding.get('plan_sha256') == inputs['plan_sha256']
            and binding.get('coordinator_sha256') == inputs['pin']['controller']['experiments/packing-midpoint/campaign.py'], 'Stage source-controller binding differs')
    expected_inputs = {n:k.sha(data) for n,data in inputs['raw'].items()}
    proof = dict(inputs['public_proof'])
    if stage == 'timing':
        timing, timing_raw, pilot_bytes = timing_input(reader,plan,inputs)
        expected_inputs.update(timing_pin=k.sha(timing_raw),pilot_record=k.sha(pilot_bytes))
        proof['timing_pin_sha256'] = timing['sha256']
        require(binding.get('timing') == timing, 'Stage timing-pin interpretation differs')
    else:
        require(binding.get('timing') is None, 'Pilot contains held-out timing pin')
    require(binding.get('input_sha256') == expected_inputs and binding.get('public_proof') == proof, 'Stage input/public-proof binding differs')
    records, rows, ordered = {}, [], []
    for directory in sorted(attempts.iterdir()) if attempts.exists() else []:
        require(directory.is_dir() and not directory.is_symlink(), 'Unsafe attempt directory')
        # Inventory every preserved byte, including partial/failed transports.
        for path in sorted(directory.rglob('*')):
            if path.is_file() or path.is_symlink(): reader.read(path)
        receipt = reader.json(directory/'receipt.json') if (directory/'receipt.json').exists() else dict(phase='uncertain')
        row = dict(attempt=directory.name, phase=receipt.get('phase'), outcome=receipt.get('outcome'), error=receipt.get('error'))
        rows.append(row)
        if receipt.get('phase') != 'accepted':
            row['admitted'] = False
            failed_path = directory/'downloaded'/'record.json'
            if failed_path.exists():
                failed_record = reader.json(failed_path)
                row['unadmitted_record'] = {n:failed_record.get(n) for n in
                    ('status','mode','pool','seed','supervisor_closed','supervisor_returncode','rejection_stage','error','runtime_stage')}
            continue
        job = receipt.get('mode'),receipt.get('pool'),receipt.get('seed')
        require(job in expected_jobs and job not in records, 'Duplicate/unregistered accepted unit')
        require(receipt.get('attempt') == directory.name and receipt.get('binding_sha256') == binding['binding_sha256'], 'Receipt identity differs')
        require(set(receipt.get('transport_sha256',{})) == {'request.json','ssh.json','ssh.stdout.tar.gz','ssh.stderr'}, 'Transport inventory set differs')
        for name,digest in receipt['transport_sha256'].items():
            require(k.sha(reader.read(directory/name)) == digest, 'Original transport bytes changed: '+name)
        require(reader.json(directory/'request.json') == c.request_for(plan,config,binding,*job)
                and reader.json(directory/'ssh.json') == dict(returncode=0,timed_out=False), 'Request/SSH status differs')
        files = c.unpack(reader.read(directory/'ssh.stdout.tar.gz'))
        for name,data in files.items():
            if name.endswith('.json'): strict_json(data)
            require(reader.read(directory/'downloaded'/name) == data, 'Extracted archive bytes changed: '+name)
        code,record = c.accept_transport(plan,config,binding,{},*job,files)
        remote_receipt = strict_json(files['transport.json'])
        require(finite(remote_receipt.get('started_unix')) and finite(remote_receipt.get('finished_unix'))
                and remote_receipt['started_unix'] <= datetime.fromisoformat(record['started_utc']).timestamp()
                <= datetime.fromisoformat(record['supervisor_closed_utc']).timestamp() <= remote_receipt['finished_unix'],
                'Remote transport does not contain the closed worker lifecycle')
        require(receipt.get('files_sha256') == {n:k.sha(v) for n,v in files.items()}
                and receipt.get('cli_returncode') == code and receipt.get('outcome') == record['status'], 'Accepted receipt/inventory differs')
        require(reader.read(canonical_dir/(c.key(*job)+'.json')) == files['record.json'], 'Canonical record differs from closed transport')
        audit = scientific_record(plan,record,inputs['manifest'])
        row.update(mode=job[0],pool=job[1],seed=job[2],status=record['status'],admitted=True,**audit)
        records[job] = record
        ordered.append((record['started_utc'],job))
    expected_files = {c.key(*job)+'.json' for job in records}
    require(not canonical_dir.exists() or {p.name for p in canonical_dir.iterdir()} == expected_files, 'Orphan canonical record')
    observed_jobs = [job for _,job in sorted(ordered)]
    require(observed_jobs == expected_jobs[:len(observed_jobs)], 'Observed unit chronology differs from registered queue')
    failed = any(row['phase'] != 'accepted' for row in rows)
    negative = any(r['status'] == 'numerical_rejection' for r in records.values())
    state = 'review_required' if failed else 'numerical_rejection' if negative else 'complete' if len(records) == len(expected_jobs) else 'collecting'
    return dict(state=state,accepted_units=len(records),successful_units=sum(r['gate_passed'] is True for r in records.values()),
                planned_units=len(expected_jobs),attempts=rows,binding_sha256=binding['binding_sha256']),records


def _single_size_rows(plan, records):
    primary, periods, contrasts, recommendations = [],[],[],[]
    by_key = {}
    for pool in plan['tensor']['pool_sizes']:
        for seed in plan['timing']['heldout_seeds']:
            record = records.get(('timing',pool,seed))
            row = dict(pool=pool,seed=seed,complete=bool(record and record.get('status') == 'measured'),
                       wall_ratio_B_over_A=None,cuda_ratio_B_over_A=None,telemetry_complete=False)
            if row['complete']:
                backend_rows = {}
                for backend in 'AB':
                    blocks = [p for p in record['periods'] if p['backend'] == backend]
                    require(len(blocks) == 2, 'Two measured periods per backend required')
                    wall = statistics.median(p['norm_calls']/p['wall_seconds'] for p in blocks)
                    event = statistics.median(p['norm_calls']/p['cuda_event_seconds'] for p in blocks)
                    cpu = sum(p['calling_thread_cpu_ns'] for p in blocks)/sum(p['normalized_rows'] for p in blocks)
                    backend_rows[backend] = wall,event
                    row.update({backend+'_wall_calls_per_second':wall,backend+'_cuda_calls_per_second':event,
                                backend+'_calling_thread_cpu_ns_per_row':cpu})
                row.update(wall_ratio_B_over_A=backend_rows['B'][0]/backend_rows['A'][0],
                           cuda_ratio_B_over_A=backend_rows['B'][1]/backend_rows['A'][1],
                           telemetry_complete=telemetry_complete(record.get('telemetry')) and all(
                               telemetry_complete(p.get('telemetry'),p.get('period_start_monotonic_seconds'),p.get('period_end_monotonic_seconds')) for p in record['periods']),
                           backend_order=''.join(p['backend'] for p in record['periods']),started_utc=record.get('started_utc'),
                           post_capture_free_bytes=record.get('resources',{}).get('after_all_capture',{}).get('free_bytes'),
                           source_hashes=k.canonical(record.get('immutable_source_hashes')).decode())
                for p in record['periods']:
                    periods.append(dict(pool=pool,seed=seed,index=p['index'],backend=p['backend'],
                        **{n:p.get(n) for n in ('replay_bursts','graph_replays','reset_calls','norm_calls','normalized_rows','modeled_xr_bytes',
                            'wall_seconds','cuda_event_seconds','calling_thread_cpu_ns','process_cpu_ns','period_start_monotonic_seconds',
                            'period_end_monotonic_seconds','period_start_unix_time_seconds','period_end_unix_time_seconds')},
                        wall_calls_per_second=p['norm_calls']/p['wall_seconds'],cuda_calls_per_second=p['norm_calls']/p['cuda_event_seconds']))
            primary.append(row); by_key[pool,seed] = row
    for pool in plan['tensor']['pool_sizes']:
        rows = [by_key[pool,seed] for seed in plan['timing']['heldout_seeds']]
        complete = all(row['complete'] for row in rows)
        exact = all(records[('timing',pool,seed)].get('validation',{}).get('active_pool_outputs_bit_exact') is True for seed in plan['timing']['heldout_seeds']) if complete else False
        headroom = complete and all((row.get('post_capture_free_bytes') or 0) >= 4*GIB for row in rows)
        telemetry = complete and all(row['telemetry_complete'] for row in rows)
        floors = complete and all(row['wall_ratio_B_over_A'] >= 1.05 and row['cuda_ratio_B_over_A'] >= 1.05 for row in rows)
        four_floors = complete and all(1/row['wall_ratio_B_over_A'] >= 1.05 and 1/row['cuda_ratio_B_over_A'] >= 1.05 for row in rows)
        recommendations.append(dict(pool=pool,complete_six_seed_coverage=complete,all_exact=exact,
            all_six_reciprocal_ratios_at_least_1_05=four_floors,
            preferred_packing=('two' if floors else 'four' if four_floors else 'neither') if complete and exact and headroom and telemetry else 'pending_or_ineligible',
            headroom_passed=headroom,complete_telemetry=telemetry,all_six_both_ratios_at_least_1_05=floors,
            eligible=bool(complete and exact and headroom and telemetry and (floors or four_floors)),criterion='chosen operational criterion; not a confidence interval or population claim'))
    for seed in plan['timing']['heldout_seeds']:
        low,high = by_key[1,seed],by_key[1152,seed]
        complete = low['complete'] and high['complete']
        matched = complete and low.get('source_hashes') == high.get('source_hashes')
        for backend in 'AB':
            contrasts.append(dict(seed=seed,backend=backend,complete=complete,immutable_inputs_matched=matched,
                wall_ratio_pool1152_over_pool1=(high[backend+'_wall_calls_per_second']/low[backend+'_wall_calls_per_second']) if matched else None,
                cuda_ratio_pool1152_over_pool1=(high[backend+'_cuda_calls_per_second']/low[backend+'_cuda_calls_per_second']) if matched else None))
    return primary,periods,contrasts,recommendations


def paired_rows(plan,records):
    primary,periods,contrasts,recommendations=[],[],[],[]
    for rows in (1024,2048):
        filtered={key:{**record,'periods':[p for p in record.get('periods',[]) if p['rows']==rows]} for key,record in records.items()}
        # Recompute aggregate telemetry for each size; all raw unit observations remain audited above.
        for record in filtered.values():
            samples=[s for p in record['periods'] for s in p.get('telemetry',{}).get('samples',[])]
            record['telemetry']=dict(status='recorded',interval_seconds=1,samples=samples,sample_count=len(samples),
                coverage_complete=all(telemetry_complete(p.get('telemetry'),p.get('period_start_monotonic_seconds'),p.get('period_end_monotonic_seconds')) for p in record['periods']))
        p,t,c,r=_single_size_rows(plan,filtered)
        for collection,target in ((p,primary),(t,periods),(c,contrasts),(r,recommendations)):
            for item in collection:
                item['rows']=rows
                if collection is p:
                    for backend in 'AB':
                        for clock in ('wall','cuda'):
                            key=backend+'_'+clock+'_calls_per_second'
                            if key in item:item[backend+'_'+clock+'_rows_per_second']=item[key]*rows
                target.append(item)
    return primary,periods,contrasts,recommendations


def interactions(primary):
    indexed={(r['rows'],r['pool'],r['seed']):r for r in primary}
    out=[]
    for pool in (1,64,1152):
        for seed in range(8001,8007):
            small,large=(indexed[m,pool,seed] for m in (1024,2048));complete=small['complete'] and large['complete']
            out.append(dict(pool=pool,seed=seed,complete=complete,
                wall_ratio_small_over_large=small['wall_ratio_B_over_A']/large['wall_ratio_B_over_A'] if complete else None,
                cuda_ratio_small_over_large=small['cuda_ratio_B_over_A']/large['cuda_ratio_B_over_A'] if complete else None))
    return out


def csv_bytes(rows):
    if not rows: return b''
    fields = list(dict.fromkeys(name for row in rows for name in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows({name:k.canonical(value).decode() if isinstance(value,(dict,list)) else value
                      for name,value in row.items()} for row in rows)
    return stream.getvalue().encode()


def pool_table(primary, pools):
    lines = ['| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |',
             '| ---: | ---: | ---: | ---: | ---: |']
    for pool in pools:
        observed = [row for row in primary if row['pool'] == pool and row['complete']]
        def metric(name):
            values = [row[name] for row in observed]
            return (f'{statistics.median(values):.4f} [{min(values):.4f}, {max(values):.4f}]'
                    if values else '—')
        lines.append(f"| {pool} | {len(observed)}/6 | {metric('wall_ratio_B_over_A')} | {metric('cuda_ratio_B_over_A')} | {sum(row['telemetry_complete'] for row in observed)}/6 |")
    return '\n'.join(lines) + '\n'


def build(root=ROOT, result=RESULT, transport=None, pilot_config=None, timing_config=None, collected=None, stage='all'):
    require(stage in ('all','pilot'), 'Unsupported audit stage')
    reader = Reader(root)
    result = reader.path(result).relative_to(reader.root)
    transport = Path(transport) if transport is not None else SOURCE/'transport'
    collected = Path(collected) if collected is not None else SOURCE/'collected'
    plan,inputs = source_inputs(reader,SOURCE)
    stages,records = {},{}
    for name,config in (('pilot',pilot_config),('timing',timing_config)):
        if stage == 'pilot' and name == 'timing':
            stages[name] = dict(state='not_audited',accepted_units=0,successful_units=0,planned_units=18,attempts=[])
            continue
        stages[name],found = audit_stage(reader,plan,inputs,transport/name,
            Path(config) if config else transport/name/'campaign-config.json',collected/name/'records',name)
        records.update(found)
    spec=cc.check(reader.json(cc.NS+'/plan.json'),reader.root,reader=reader.read)
    pin=cc.source_pin(reader.root,publication=False)
    reader.read(cc.BASE+'/CONTINUATION_PIN.json')
    for name in cc.CONTROLS:reader.read(name)
    original_keys={job for job in records if job[0]=='timing'}
    require(original_keys=={tuple(j) for j in spec['original_closed_jobs']},'Original eleven complete units changed')
    stages['continuation'],found=audit_stage(reader,plan,inputs,result/'transport/timing',
        result/'transport/timing/campaign-config.json',result/'collected/timing/records','timing',
        expected_jobs=[tuple(j) for j in spec['remaining_jobs']])
    require(not set(found).intersection(records),'Duplicate complete seed/pool from separate episodes')
    records.update(found)
    primary,periods,contrasts,recommendations = paired_rows(plan,records)
    for rows in (primary,periods):
        for row in rows:row['episode']='original_20261201' if ('timing',row['pool'],row['seed']) in original_keys else 'continuation_20261202'
    pilots = [r for r in records.values() if r['mode'] == 'pilot']
    pilot_rows,nvml,unit_rows = [],[],[]
    for job,record in sorted(records.items(),key=lambda item:(item[0][0],item[0][2],item[0][1] or 0)):
        unit_rows.append(dict(mode=job[0],pool=job[1],seed=job[2],status=record['status'],gate_passed=record['gate_passed'],
            supervisor_closed=record['supervisor_closed'],started_utc=record['started_utc'],finished_utc=record['finished_utc'],
            source_revision=inputs['pin']['qualification_revision'],rejection_stage=record.get('rejection_stage'),
            ineligible_period_observations=len(record.get('ineligible_period_observations',[]))))
        for condition in record.get('pilot_conditions',[]):
            for sample in condition.get('samples',[]):
                pilot_rows.append(dict(rows=condition['rows'],backend=condition['backend'],pool=condition['pool'],index=sample['index'],
                    replay_count=sample['replay_count'],wall_seconds=sample['wall_seconds'],cuda_event_seconds=sample['cuda_event_seconds'],
                    graph_replays=sample.get('graph_replays'),reset_calls=sample.get('reset_calls'),norm_calls=sample.get('norm_calls'),
                    admitted=record['status']=='qualified'))
        for period in record.get('periods',[]):
            for sample in period.get('telemetry',{}).get('samples',[]):
                nvml.append(dict(rows=period['rows'],pool=job[1],seed=job[2],period=period['index'],backend=period['backend'],**sample))
    successful_timings = sum(r.get('status') == 'measured' for r in records.values())
    dataset = 'complete' if stages['continuation']['state'] == 'complete' and successful_timings == 18 else 'collecting'
    if any(s['state'] in ('review_required','numerical_rejection') for s in stages.values()): dataset = 'review_required'
    if dataset == 'review_required':
        for item in recommendations:
            item.update(eligible=False,blocked_by_transport_or_numerical_review=True)
    if reader.path(transport/'PAUSED').exists() and dataset == 'collecting': dataset = 'paused'
    for path in (Path(__file__),Path(__file__).with_name('test_report.py')):
        if path.is_relative_to(reader.root) and path.exists(): reader.read(path)
    summary = dict(schema_version=1,study_id=plan['study_id'],dataset_state=dataset,registered=plan['registered'],audit_stage=stage,
        pilot_state=stages['pilot']['state'],timing_state=stages['timing']['state'],stages=stages,
        observed_pilot_units=len(pilots),successful_pilot_units=sum(r['status']=='qualified' for r in pilots),
        registered_timing_units=18,successful_timing_units=successful_timings,registered_periods=144,observed_admitted_periods=len(periods),paired_size_interactions=interactions(primary),
        total_admitted_cuda_event_seconds=sum(p['cuda_event_seconds'] for p in periods),
        total_admitted_period_wall_seconds=sum(p['wall_seconds'] for p in periods),
        calibration=calibration(pilots[0]['pilot_conditions']) if pilots and pilots[0]['status']=='qualified' else None,
        recommendations=recommendations,continuous_session_utilization_claim=False,hardware_counter_collection=False,
        cross_study_causal_warp_count_claim=False,
        continuation=dict(episode_id=spec['continuation_id'],source_revision=pin['revision'],controller=pin['controller'],original_units=11,new_units=len(found),cancelled_checkpoint_periods=6,cancelled_periods_admitted=0,spans_dates=True,interpretation=spec['interpretation']),
        method=dict(rates='per backend median of two period norm_calls/actual duration; paired ratio B/A per seed/pool',
                    cpu='sum calling-thread loop CPU / sum actual normalized rows; includes inter-burst bookkeeping',
                    input_distribution='One deterministic torch.randn CUDA BF16 X/R pair and shared random BF16 weight per seed; the same immutable sources are copied to every active slot before every normalization',
                    traffic='16 modeled X/R bytes per element; excludes weights/cache/extra C rereads; not measured HBM bandwidth',
                    scope=plan['scope'],uncertainty='descriptive six matched seeds on one H100; no confidence interval or independent-sample claim'),
        source=dict(qualification_revision=inputs['pin']['qualification_revision'],pipeline_pin_sha256=k.sha(inputs['raw']['pipeline_pin']),
                    plan_sha256=inputs['plan_sha256'],eligibility_sha256=inputs['public_proof']['eligibility_sha256'],
                    manifest_sha256=k.sha(inputs['raw']['build_manifest']),extension_sha256=plan['operator']['extension_sha256'],
                    candidate_cubin_sha256=plan['registration']['qualified_candidate_codegen']['artifact_sha256']['cubin'],
                    candidate_codegen_identity=plan['registration']['qualified_candidate_codegen'],
                    prerequisite_qualification_revision=plan['registration']['prior_ablation_qualification_revision'],
                    prerequisite_summary_sha256=plan['registration']['prior_ablation_summary_sha256'],
                    prerequisite_reporter_sha256=plan['registration']['prior_qualification_report_sha256'],
                    controller=inputs['pin']['controller'],
                    verification_scope='Local bytes versus preserved external pins; no Git, SSH, source rebuild or runtime re-execution'),
        inputs_sha256=dict(sorted(reader.inventory.items())))
    prose = '# Resumed paired1024/2048-row four-versus-two packing comparison\n\n'
    prose += spec['interpretation']+'\n\n'
    prose += f"State: **{dataset}**. Closed pilot: {summary['successful_pilot_units']}/1; successful held-out units:{successful_timings}/18; admitted periods:{len(periods)}/144.\n\n"
    prose += 'A=four packing;B=two packing;C is an untimed fresh full2048-row reference. Four disjoint full output tensors allocate72GiB at both sizes.1024-prefix and2048-full views intentionally share each backend slot base; every period validates full2048-row active outputs, including the1024-row tail.\n\n'
    prose += 'A fresh12-condition pilot freezes separate work counts per size. Each unit has two ABBA/BAAB groups, eight periods total. Rates and interactions are paired descriptive observations, not independent samples or confidence intervals. Whole variants and row count change several factors together; no isolated warp/register/occupancy/cache/DRAM cause or serving/energy claim is made.\n\n'
    for rows in (1024,2048):
        prose += f'## {rows} rows\n\n'+pool_table([r for r in primary if r['rows']==rows],plan['tensor']['pool_sizes'])+'\n'
    prose += 'The5% preference criterion applies separately per size/pool: both clocks, all6seeds, exactness, headroom and complete telemetry. Incomplete cohorts remain pending. Interactions are (B/A1024)/(B/A2048), retained per seed/pool in interaction.csv. NVML samples are period points with raw gaps retained, not whole-session averages or energy.\n'
    outputs = {'summary.json':k.canonical(summary)+b'\n','REPORT.md':prose.encode(),
        'interaction.csv':csv_bytes(interactions(primary)),'primary.csv':csv_bytes(primary),'periods.csv':csv_bytes(periods),'pool-contrast.csv':csv_bytes(contrasts),
        'pilot.csv':csv_bytes(pilot_rows),'nvml.csv':csv_bytes(nvml),'units.csv':csv_bytes(unit_rows)}
    inventory = dict(reader.inventory)
    for name,data in outputs.items(): inventory[(result/name).as_posix()] = k.sha(data)
    outputs['SHA256SUMS'] = ''.join(digest+'  '+name+'\n' for name,digest in sorted(inventory.items())).encode()
    return summary,outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--results',type=Path,default=RESULT)
    parser.add_argument('--transport',type=Path)
    parser.add_argument('--collected',type=Path)
    parser.add_argument('--pilot-config',type=Path)
    parser.add_argument('--timing-config',type=Path)
    parser.add_argument('--stage',choices=('all','pilot'),default='all')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args(argv)
    try:
        summary,outputs = build(args.root,args.results,args.transport,args.pilot_config,args.timing_config,args.collected,args.stage)
        target = Reader(args.root).path(args.results)
        if args.verify:
            for name,data in outputs.items():
                require((target/name).is_file() and (target/name).read_bytes() == data, 'Export differs: '+name)
        elif not args.check_only:
            for name,data in outputs.items(): c.atomic(target/name,data)
        print(json.dumps(dict(state=summary['dataset_state'],pilot=summary['pilot_state'],timing_units=summary['successful_timing_units'],
                              verify=args.verify,check_only=args.check_only),sort_keys=True))
        return 0
    except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:
        print(type(exc).__name__+': '+str(exc),file=__import__('sys').stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
