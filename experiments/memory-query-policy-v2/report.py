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

import campaign as c
import protocol as k
import graph_metadata as gm

ROOT = Path(__file__).resolve().parents[2]
RESULT = Path('results/memory-query-policy-v2')
PRIOR = Path('results/current-four-physical-qualification')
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
    require(isinstance(conditions, list) and len(conditions) == 6, 'Six pilot conditions required')
    seen, projections = set(), []
    for condition in conditions:
        key = condition.get('backend'), condition.get('pool')
        require(key in {(b,p) for b in 'AB' for p in (1,64,1152)} and key not in seen, 'Duplicate/invalid pilot condition')
        seen.add(key)
        samples = condition.get('samples')
        require(isinstance(samples, list) and len(samples) == 5, 'Five R8 samples required')
        require(all(s.get('replay_count') == 8 and all(finite(s.get(n), positive=True)
                    for n in ('wall_seconds','cuda_event_seconds')) for s in samples), 'Invalid R8 pilot duration')
        projections.append(dict(backend=key[0], pool=key[1],
            median_cuda_event_seconds=statistics.median(s['cuda_event_seconds'] for s in samples),
            median_wall_seconds=statistics.median(s['wall_seconds'] for s in samples)))
    bursts = math.ceil(30 / min(p['median_cuda_event_seconds'] for p in projections))
    for item in projections:
        item.update(projected_cuda_event_seconds=bursts * item['median_cuda_event_seconds'],
                    projected_wall_seconds=bursts * item['median_wall_seconds'])
    result = dict(replay_bursts_per_period=bursts, condition_projections=projections,
        fastest_projected_cuda_event_seconds=min(p['projected_cuda_event_seconds'] for p in projections),
        slowest_projected_wall_seconds=max(p['projected_wall_seconds'] for p in projections))
    require(result['slowest_projected_wall_seconds'] <= 90, 'Pilot wall projection exceeds 90 seconds')
    return result


def source_inputs(reader, result=RESULT):
    plan_bytes = reader.read('experiments/memory-query-policy-v2/plan.json')
    plan = strict_json(plan_bytes)
    k.require_registered(plan)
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
    old_plan = reader.json('experiments/current-four-physical-qualification/plan.json')
    old_proof = dict(qualification_revision=prior['qualification_revision'], pin_sha256=k.sha(raw['source_pin']),
        prior_native_summary_sha256=old_plan['registration']['prior_native_summary_sha256'],
        prior_current_summary_sha256=old_plan['registration']['prior_current_summary_sha256'],
        prior_positive_summary_sha256=old_plan['registration']['prior_ablation_summary_sha256'],
        prior_positive_matched_audit_sha256=old_plan['registration']['prior_ablation_matched_audit_sha256'])
    eligibility = k.sha(k.canonical(dict(summary=k.sha(raw['ablation_summary']), matched_audit=k.sha(raw['matched_audit']),
        ablation_pin=k.sha(raw['source_pin']), manifest=k.sha(raw['build_manifest']), extension=manifest['extension']['sha256'],
        pipeline_pin=k.sha(raw['pipeline_pin']), ablation_proof=old_proof)))
    import native_proof
    native_proof.closed_midpoint(plan,reader.root,read=reader.read)
    native_proof.check(plan,reader.root,k.CONTROL_NAMES,read=reader.read)
    proof = dict(capability_scope='gpu',plan_sha256=k.sha(k.canonical(plan)), eligibility_sha256=eligibility,
        pipeline_pin_sha256=k.sha(raw['pipeline_pin']), ablation_pin_sha256=k.sha(raw['source_pin']),
        manifest_sha256=k.sha(raw['build_manifest']), extension_sha256=manifest['extension']['sha256'],
        timing_pin_sha256=None, source_identity=identity, manifest=manifest)
    return plan, dict(raw=raw, objects=objects, pin=pin, plan_sha256=k.sha(plan_bytes), public_proof=proof,
                      source_files=sources, manifest=manifest)


def timing_input(reader, plan, inputs, result=RESULT):
    path = result/'TIMING_PIN.json'
    raw, pin = reader.read(path), reader.json(path)
    require(hex_value(pin.get('pilot_publication_revision'),40), 'Invalid pilot publication revision')
    name = pin.get('pilot_record_path')
    require(isinstance(name,str) and name.startswith('results/memory-query-policy-v2/')
            and '..' not in Path(name).parts and not Path(name).is_absolute(), 'Unsafe pilot publication path')
    pilot_bytes = reader.read(name)
    pilot = strict_json(pilot_bytes)
    require(k.sha(pilot_bytes) == pin.get('pilot_record_sha256'), 'Timing pin pilot bytes differ')
    require(pilot.get('public_proof') == pin.get('pilot_public_proof') == inputs['public_proof'], 'Timing pin pilot proof differs')
    require(pilot.get('status') == 'qualified' and pilot.get('gate_passed') is True
            and pilot.get('supervisor_closed') is True and pilot.get('supervisor_returncode') == 0,
            'Timing pin pilot not positively qualified and closed')
    k.validate_completed_record(plan,pilot,mode='pilot',pool=None,seed=8200)
    derived = calibration(pilot['pilot_conditions'])
    require(pin.get('schema_version') == 1 and pin.get('study_id') == plan['study_id']
            and pin.get('state') == 'frozen' and pin.get('plan_sha256') == inputs['plan_sha256']
            and pin.get('eligibility_sha256') == inputs['public_proof']['eligibility_sha256']
            and pin.get('pilot_seed') == 8200 and pin.get('pool_sizes') == plan['tensor']['pool_sizes']
            and all(pin.get(n) == value for n,value in derived.items()), 'Timing pin calibration/schema differs')
    return dict(sha256=k.sha(raw), replay_bursts_per_period=derived['replay_bursts_per_period'], pin=pin,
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


def telemetry_complete(telemetry,start=None,end=None):
    if not isinstance(telemetry,dict):return False
    if 'strict_operational_eligible' in telemetry:
        return telemetry.get('lifecycle_qualified') is True and telemetry.get('strict_operational_eligible') is True
    periods=telemetry.get('periods',[])
    return bool(periods) and all(telemetry_complete(period) for period in periods)


def measure_observation(block, expected_bursts):
    require(block.get('replay_bursts') == expected_bursts and block.get('graph_replays') == expected_bursts*8
            and block.get('reset_calls') == expected_bursts*8*1152
            and block.get('norm_calls') == expected_bursts*8*1152, 'Measured block work counters differ')
    bursts = block.get('bursts')
    require(isinstance(bursts,list) and len(bursts) == expected_bursts, 'Per-burst coverage incomplete')
    require(all(row.get('index') == i and row.get('graph_replays') == 8
                and finite(row.get('cuda_event_seconds'),positive=True) for i,row in enumerate(bursts)), 'Per-burst event evidence differs')
    require(finite(block.get('cuda_event_seconds'),positive=True)
            and math.isclose(sum(b['cuda_event_seconds'] for b in bursts),block['cuda_event_seconds'],rel_tol=1e-12,abs_tol=1e-9), 'Summed CUDA-event duration differs')
    require(block.get('normalized_rows') == block['norm_calls']*2048
            and block.get('modeled_xr_bytes') == block['norm_calls']*ELEMENTS*16, 'Actual normalized work differs')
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
    require(reset.get('x_bit_mismatches') == 0 and reset.get('residual_bit_mismatches') == 0, 'Reset bit-copy did not qualify')
    codegen = record.get('compiled_codegen',{})
    candidate = codegen.get('candidate',{})
    expected = k.validate_codegen_identity(plan['registration']['qualified_candidate_codegen'])
    actual = dict(num_warps=candidate.get('num_warps'),n_regs=candidate.get('n_regs'),n_spills=candidate.get('n_spills'),
                  artifact_sha256={name:candidate.get('artifact_sha256',{}).get(name) for name in ('ptx','cubin')})
    require(actual == expected, 'Candidate compiled identity/resources differ')
    reset_codegen=codegen.get('reset',{})
    actual_reset=dict(num_warps=reset_codegen.get('num_warps'),n_regs=reset_codegen.get('n_regs'),n_spills=reset_codegen.get('n_spills'),artifact_sha256={name:reset_codegen.get('artifact_sha256',{}).get(name) for name in ('ptx','cubin')})
    require(actual_reset==k.RESET_CODEGEN,'Original reset binary/resources differ')
    require(set(codegen) == {'reset','candidate'}, 'Missing reset/candidate code generation metadata')
    for label,metadata in codegen.items():
        for kind,digest in metadata.get('artifact_sha256',{}).items():
            require(hex_value(digest) and any(name.startswith(label+'-') and name.endswith('.'+kind)
                    and descriptor.get('sha256') == digest for name,descriptor in record.get('compiled_artifacts',{}).items()), 'Codegen metadata lacks retained artifact: '+label+'/'+kind)
    pools = plan['tensor']['pool_sizes'] if record['mode'] == 'pilot' else [record['pool']]
    require(set(record.get('graphs',{})) == {b+'-p'+str(p) for b in 'AB' for p in pools}, 'Graph condition coverage differs')
    for pool in pools:
        fingerprints = []
        for backend in 'AB':
            graph = record['graphs'][backend+'-p'+str(pool)]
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
                measure_observation(sample,1)
        derived = calibration(record['pilot_conditions'])
        require(record.get('calibration') == derived, 'Recorded pilot calibration differs from raw samples')
    else:
        for period in record['periods']:
            for observed in (period.get('pre_validation'),period.get('validation')):
                references.add(validation_observation(observed,record['pool'],sources)); checks += 1
            measure_observation(period,period['replay_bursts'])
        samples = [s for period in record['periods'] for s in period.get('telemetry',{}).get('samples',[])]
        require(record.get('telemetry',{}).get('samples',[]) == samples, 'Aggregate NVML samples differ from measured-period samples')
    require(len(references) == 1, 'Fresh C reference outputs changed within this seed/unit')
    complete = (record['mode'] == 'timing' and telemetry_complete(record.get('telemetry')) and all(
        telemetry_complete(p.get('telemetry'),p.get('period_start_monotonic_seconds'),p.get('period_end_monotonic_seconds')) for p in record['periods']))
    return dict(scientific_passed=True, telemetry_complete=complete, exactness_observations=checks,
                reference_outputs_sha256=list(next(iter(references))), post_capture_free_bytes=resources['after_all_capture']['free_bytes'])


def audit_stage(reader, plan, inputs, stage_dir, config_path, canonical_dir, stage):
    stage_dir, canonical_dir = reader.path(stage_dir), reader.path(canonical_dir)
    attempts = stage_dir/'attempts'
    if not (stage_dir/'binding.json').exists():
        require(not attempts.exists() or not any(attempts.iterdir()), 'Attempts without immutable stage binding')
        require(not canonical_dir.exists() or not any(canonical_dir.iterdir()), 'Canonical records without stage binding')
        return dict(state='pending',accepted_units=0,successful_units=0,planned_units=len(c.jobs(plan,stage)),attempts=[]), {}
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
            and binding.get('dependency_controller') == inputs['objects']['source_pin']['controller']
            and binding.get('source_files') == inputs['source_files']
            and binding.get('plan_sha256') == inputs['plan_sha256']
            and binding.get('coordinator_sha256') == inputs['pin']['controller']['experiments/memory-query-policy-v2/campaign.py'], 'Stage source-controller binding differs')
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
        if any((directory/name).exists() for name in ('original-failure','recovery','RECONCILIATION.json')):
            from recovery_audit import audit_reconciliation
            reader.read(Path(__file__).with_name('recovery_audit.py'))
            row['transport_recovered'] = audit_reconciliation(directory,reader,c.request_for(plan,config,binding,*job),receipt)
        require(job in c.jobs(plan,stage) and job not in records, 'Duplicate/unregistered accepted unit')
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
        if record.get('status') in ('qualified','measured'):
            import sampler_metrics
            raw_artifacts={name:files['record-artifacts/'+name] for name in record['compiled_artifacts']}
            blocks=[(condition['backend'],sample) for condition in record.get('pilot_conditions',[]) for sample in condition['samples']] if stage=='pilot' else [(p['backend'],p) for p in record['periods']]
            details=[]
            for backend,block in blocks:
                rebuilt=sampler_metrics.verify_observation(block,backend,record,plan,inputs['pin']['controller'],inputs['public_proof']['pipeline_pin_sha256'],raw_artifacts)
                details.append(dict(method=plan['sampler_diagnostic'][backend],profile=plan['sampler_diagnostic']['profiles'][backend],backend=backend,
                    period_start=block['period_start_monotonic_seconds'],period_end=block['period_end_monotonic_seconds'],
                    legacy_start_complete=rebuilt['classification']['legacy_start_coverage_complete'],
                    strict_operational_eligible=rebuilt['classification']['strict_operational_eligible'],
                    common_operational_eligible=rebuilt['classification']['common_operational_eligible'],
                    original_full_field_start_coverage_complete=rebuilt['classification']['original_full_field_start_coverage_complete'],
                    closed=rebuilt['closed'],scope='Raw sampler-loop counters and whole owning-process usage; Both A and B use separately owned reader processes; parent replay CPU excludes both readers.'))
            audit['sampler_lifecycle_observations']=details
        row.update(mode=job[0],pool=job[1],seed=job[2],status=record['status'],admitted=True,**audit)
        records[job] = record
        ordered.append((record['started_utc'],job))
    expected_files = {c.key(*job)+'.json' for job in records}
    require(not canonical_dir.exists() or {p.name for p in canonical_dir.iterdir()} == expected_files, 'Orphan canonical record')
    expected_jobs = c.jobs(plan,stage)
    observed_jobs = [job for _,job in sorted(ordered)]
    require(observed_jobs == expected_jobs[:len(observed_jobs)], 'Observed unit chronology differs from registered queue')
    failed = any(row['phase'] != 'accepted' for row in rows)
    negative = any(r['status'] == 'numerical_rejection' for r in records.values())
    state = 'review_required' if failed else 'numerical_rejection' if negative else 'complete' if len(records) == len(expected_jobs) else 'collecting'
    return dict(state=state,accepted_units=len(records),successful_units=sum(r['gate_passed'] is True for r in records.values()),
                planned_units=len(expected_jobs),attempts=rows,binding_sha256=binding['binding_sha256']),records


def paired_rows(plan, records):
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
                    row[backend+'_common_field_periods_eligible']=sum(p['telemetry'].get('common_operational_eligible') is True for p in blocks)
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
    all_rows=list(by_key.values());complete=len(all_rows)==18 and all(row['complete'] for row in all_rows)
    observed=[record for job,record in records.items() if job[0]=='timing' and record.get('status')=='measured']
    process_periods=[period for record in observed for period in record['periods'] if period['backend']=='B']
    process_complete=complete and len(process_periods)==36 and all(period['telemetry'].get('common_operational_eligible') is True for period in process_periods)
    floors=complete and all(row['wall_ratio_B_over_A']>=.99 and row['cuda_ratio_B_over_A']>=.99 for row in all_rows)
    exact=complete and all(record.get('validation',{}).get('active_pool_outputs_bit_exact') is True for record in observed)
    headroom=complete and all((row.get('post_capture_free_bytes') or 0)>=4*GIB for row in all_rows)
    recommendations.append(dict(pool='all',complete_eighteen_seed_pool_pairs=complete,all_exact=exact,
        headroom_passed=headroom,observed_omission_periods=len(process_periods),all36omission_periods_common_field_eligible=process_complete,
        all18pairs_both_ratios_at_least_0_99=floors,eligible=bool(complete and exact and headroom and process_complete and floors),
        original_full_memory_requirement_replaced=False,
        criterion='Narrower query policy: all36 B periods pass common utilization/power/temperature API/status/start-gap coverage, lifecycle and missing/backwards/query-end guards; all18 paired wall/event ratios >=.99, exactness/headroom. Memory bytes are explicitly absent. The earlier full-memory rule remains separate and cannot pass for B. No isolated cause, population CI, energy or engine-default claim.'))
    for seed in plan['timing']['heldout_seeds']:
        low,high = by_key[1,seed],by_key[1152,seed]
        complete = low['complete'] and high['complete']
        matched = complete and low.get('source_hashes') == high.get('source_hashes')
        for backend in 'AB':
            contrasts.append(dict(seed=seed,backend=backend,complete=complete,immutable_inputs_matched=matched,
                wall_ratio_pool1152_over_pool1=(high[backend+'_wall_calls_per_second']/low[backend+'_wall_calls_per_second']) if matched else None,
                cuda_ratio_pool1152_over_pool1=(high[backend+'_cuda_calls_per_second']/low[backend+'_cuda_calls_per_second']) if matched else None))
    return primary,periods,contrasts,recommendations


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
    transport = Path(transport) if transport is not None else result/'transport'
    collected = Path(collected) if collected is not None else result/'collected'
    plan,inputs = source_inputs(reader,result)
    stages,records = {},{}
    for name,config in (('pilot',pilot_config),('timing',timing_config)):
        if stage == 'pilot' and name == 'timing':
            stages[name] = dict(state='not_audited',accepted_units=0,successful_units=0,planned_units=18,attempts=[])
            continue
        stages[name],found = audit_stage(reader,plan,inputs,transport/name,
            Path(config) if config else transport/name/'campaign-config.json',collected/name/'records',name)
        records.update(found)
    primary,periods,contrasts,recommendations = paired_rows(plan,records)
    pilots = [r for r in records.values() if r['mode'] == 'pilot']
    pilot_rows,nvml,unit_rows = [],[],[]
    for job,record in sorted(records.items(),key=lambda item:(item[0][0],item[0][2],item[0][1] or 0)):
        unit_rows.append(dict(mode=job[0],pool=job[1],seed=job[2],status=record['status'],gate_passed=record['gate_passed'],
            supervisor_closed=record['supervisor_closed'],started_utc=record['started_utc'],finished_utc=record['finished_utc'],
            source_revision=inputs['pin']['qualification_revision'],rejection_stage=record.get('rejection_stage'),
            ineligible_period_observations=len(record.get('ineligible_period_observations',[]))))
        for condition in record.get('pilot_conditions',[]):
            for sample in condition.get('samples',[]):
                pilot_rows.append(dict(backend=condition['backend'],pool=condition['pool'],index=sample['index'],
                    replay_count=sample['replay_count'],wall_seconds=sample['wall_seconds'],cuda_event_seconds=sample['cuda_event_seconds'],
                    graph_replays=sample.get('graph_replays'),reset_calls=sample.get('reset_calls'),norm_calls=sample.get('norm_calls'),
                    admitted=record['status']=='qualified'))
        for period in record.get('periods',[]):
            for sample in period.get('telemetry',{}).get('samples',[]):
                nvml.append(dict(pool=job[1],seed=job[2],period=period['index'],backend=period['backend'],**sample))
    successful_timings = sum(r.get('status') == 'measured' for r in records.values())
    dataset = 'complete' if stages['timing']['state'] == 'complete' and successful_timings == 18 else 'collecting'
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
        registered_timing_units=18,successful_timing_units=successful_timings,registered_periods=72,observed_admitted_periods=len(periods),
        total_admitted_cuda_event_seconds=sum(p['cuda_event_seconds'] for p in periods),
        total_admitted_period_wall_seconds=sum(p['wall_seconds'] for p in periods),
        calibration=calibration(pilots[0]['pilot_conditions']) if pilots and pilots[0]['status']=='qualified' else None,
        recommendations=recommendations,continuous_session_utilization_claim=False,hardware_counter_collection=False,
        cross_study_causal_warp_count_claim=False,
        method=dict(rates='per backend median of two period norm_calls/actual duration; paired ratio B/A per seed/pool',
                    cpu='Replay calling-thread and parent-process loop CPU omit the separate sampler process; reader-loop and owning-process-at-close counters are separately scoped. No total CPU-saving inference',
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
    prose = '# Matched full versus explicitly memory-omitting process queries\n\n'
    prose += f"State: **{dataset}**. Closed pilot:{summary['successful_pilot_units']}/1; held-out units:{successful_timings}/18; admitted periods:{len(periods)}/72.\n\n"
    prose += 'A=initialized independent process with full scalar queries; B=initialized independent process omitting only live memory-information queries. Both GPU arms execute the identical original four-packing/reset, full2048-row exactness checks and72GiB allocation. READY/profile identity precedes measured GPU work. Native lifecycle qualification is separate from loaded coverage.\n\n'
    prose += pool_table(primary,plan['tensor']['pool_sizes'])+'\n'
    prose += 'The table retains the earlier full-field telemetry criterion; B cannot satisfy it because used/total/free memory are explicitly null. Separate A/B common-field period counts are in primary.csv. The narrower chosen criterion requires all36 B periods to pass actual utilization/power/temperature fields/API statuses, original1.5s start/edge gaps, orderly lifecycle and no missing/backwards/query-end-overrun guard; all18 paired wall/event ratios must be>=.99 with exactness/headroom.\n\n'
    prose += 'A full-profile memory-only error can leave common fields valid while full-field coverage fails; all statuses and errors remain. No cached, zero-filled or interpolated memory is allowed. Allocation/headroom checks outside B intervals are separately scoped and do not provide B continuous memory coverage. Query-policy changes also change scheduling and driver interaction; host wrappers do not establish pure API latency or a GIL/driver cause.\n\n'
    prose += 'Every retained frame is reclassified from authenticated raw bytes. Both parent replay CPU counters omit their separate reader processes. Reader-loop and whole-process-at-close scopes remain separate. Point resources are not time-weighted whole-session utilization or energy. No independent-sample CI or serving/default-engine claim.\n\n'
    for item in recommendations:prose += 'Narrower common-field policy eligibility: '+str(item['eligible'])+'. This does not replace the earlier full-memory requirement; partial data remains pending.\n'
    outputs = {'summary.json':k.canonical(summary)+b'\n','REPORT.md':prose.encode(),
        'primary.csv':csv_bytes(primary),'periods.csv':csv_bytes(periods),'pool-contrast.csv':csv_bytes(contrasts),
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
