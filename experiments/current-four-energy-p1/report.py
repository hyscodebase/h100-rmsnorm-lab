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
import energy_counter as ec

ROOT = Path(__file__).resolve().parents[2]
RESULT = Path('results/current-four-energy-p1')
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
    require(isinstance(conditions, list) and len(conditions) == 2, 'Two P1 pilot conditions required')
    seen, projections = set(), []
    for condition in conditions:
        key = condition.get('backend'), condition.get('pool')
        require(key in {(b,1) for b in 'AB'} and key not in seen, 'Duplicate/invalid pilot condition')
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


def prior_pipeline_inputs(reader, plan):
    """Offline counterpart of the publication gate; never invoke its Git wrapper."""
    reg = plan['registration']
    names = {name: reg[field] for name,field in (
        ('summary','prior_pipeline_summary_path'),('primary','prior_pipeline_primary_path'),
        ('report','prior_pipeline_report_path'),('review','prior_pipeline_final_review_path'),
        ('reporter','prior_pipeline_reporter_path'))}
    raw = {name:reader.read(path) for name,path in names.items()}
    for name,field in (('summary','prior_pipeline_summary_sha256'),('primary','prior_pipeline_primary_sha256'),
                       ('report','prior_pipeline_report_sha256'),('review','prior_pipeline_final_review_sha256'),
                       ('reporter','prior_pipeline_reporter_sha256')):
        require(k.sha(raw[name]) == reg[field], 'Prior complete pipeline bytes differ: '+name)
    summary,review = strict_json(raw['summary']),strict_json(raw['review'])
    source = summary.get('source',{})
    require(source.get('qualification_revision') == reg['prior_pipeline_controller_revision']
            and source.get('pipeline_pin_sha256') == reg['prior_pipeline_pin_sha256']
            and k.sha(k.canonical(source)) == reg['prior_pipeline_source_summary_sha256']
            and k.sha(k.canonical(source.get('controller'))) == reg['prior_pipeline_controller_sha256'],
            'Prior complete pipeline source/pin/controller differs')
    inventory = summary.get('inputs_sha256')
    require(isinstance(inventory,dict) and inventory, 'Prior pipeline input inventory missing')
    for name,digest in inventory.items():
        require(hex_value(digest) and k.sha(reader.read(name)) == digest, 'Prior pipeline declared input differs: '+name)
    require(reg['prior_pipeline_timing_pin_sha256'] in inventory.values(), 'Prior timing pin is absent from its input inventory')
    gate = k.validate_positive_pipeline_summary(summary,raw['primary'],raw['report'],review,reg,
        summary_bytes=raw['summary'],final_review_bytes=raw['review'])
    return dict(summary=summary,review=review,gate=gate,raw=raw,
        publication_revision=reg['prior_pipeline_publication_revision'],
        verification_scope='Local original bytes versus registered publication hashes and full declared input inventory; Git objects are not re-fetched')


def source_inputs(reader, result=RESULT):
    plan_bytes = reader.read('experiments/current-four-energy-p1/plan.json')
    plan = strict_json(plan_bytes)
    k.require_registered(plan)
    prior_pipeline = prior_pipeline_inputs(reader,plan)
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
        pipeline_pin=k.sha(raw['pipeline_pin']), prior_pipeline_summary_sha256=plan['registration']['prior_pipeline_summary_sha256'],
        ablation_proof=old_proof)))
    proof = dict(plan_sha256=k.sha(k.canonical(plan)), eligibility_sha256=eligibility,
        pipeline_pin_sha256=k.sha(raw['pipeline_pin']), ablation_pin_sha256=k.sha(raw['source_pin']),
        manifest_sha256=k.sha(raw['build_manifest']), extension_sha256=manifest['extension']['sha256'],
        prior_pipeline_summary_sha256=plan['registration']['prior_pipeline_summary_sha256'],
        timing_pin_sha256=None, source_identity=identity, manifest=manifest)
    return plan, dict(raw=raw, objects=objects, pin=pin, plan_sha256=k.sha(plan_bytes), public_proof=proof,
                      source_files=sources, manifest=manifest,prior_pipeline=prior_pipeline)


def timing_input(reader, plan, inputs, result=RESULT):
    path = result/'TIMING_PIN.json'
    raw, pin = reader.read(path), reader.json(path)
    require(hex_value(pin.get('pilot_publication_revision'),40), 'Invalid pilot publication revision')
    name = pin.get('pilot_record_path')
    require(isinstance(name,str) and name.startswith('results/current-four-energy-p1/')
            and '..' not in Path(name).parts and not Path(name).is_absolute(), 'Unsafe pilot publication path')
    pilot_bytes = reader.read(name)
    pilot = strict_json(pilot_bytes)
    require(k.sha(pilot_bytes) == pin.get('pilot_record_sha256'), 'Timing pin pilot bytes differ')
    require(pilot.get('public_proof') == pin.get('pilot_public_proof') == inputs['public_proof'], 'Timing pin pilot proof differs')
    require(pilot.get('status') == 'qualified' and pilot.get('gate_passed') is True
            and pilot.get('supervisor_closed') is True and pilot.get('supervisor_returncode') == 0,
            'Timing pin pilot not positively qualified and closed')
    k.validate_completed_record(plan,pilot,mode='pilot',pool=None,seed=7300)
    derived = calibration(pilot['pilot_conditions'])
    require(pin.get('schema_version') == 1 and pin.get('study_id') == plan['study_id']
            and pin.get('state') == 'frozen' and pin.get('plan_sha256') == inputs['plan_sha256']
            and pin.get('eligibility_sha256') == inputs['public_proof']['eligibility_sha256']
            and pin.get('pilot_seed') == 7300 and pin.get('pool_sizes') == plan['tensor']['pool_sizes']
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


def energy_observation(block):
    """Recompute counter and context admission from raw observations."""
    require(block.get('work_performed') is True, 'Primary energy requires performed work')
    start,end = block.get('work_start_ns'),block.get('work_end_ns')
    require(all(isinstance(block.get(name),dict) and block[name].get('field_id') == 83
                for name in ('energy_opening','energy_closing')), 'Primary energy endpoints must be field83')
    require(type(start) is int and type(end) is int and end > start
            and block.get('work_clock') == 'time.perf_counter_ns'
            and math.isclose((end-start)/1e9,block['wall_seconds'],rel_tol=1e-12,abs_tol=1e-12),
            'Energy and throughput work bounds differ')
    value = ec.validate_pair(block.get('energy_opening'),block.get('energy_closing'),start,end,
        expected_rows=block['normalized_rows'],max_padding_ns=50_000_000)
    require(block.get('energy') == value, 'Recorded energy differs from raw counter/timestamp recomputation')
    pid = block.get('observer_pid')
    before = ec.resource_process_admissible(block.get('resource_before'),own_pid=pid)
    after = ec.resource_process_admissible(block.get('resource_after'),own_pid=pid)
    require(block.get('resource_admission_before') == before
            and block.get('resource_admission_after') == after, 'Recorded process-context admission differs')
    valid = value['status'] == 'valid' and before['eligible'] is True and after['eligible'] is True
    admission = dict(status='valid' if valid else 'inconclusive',counter_pair_status=value['status'],
        reason=None if valid else 'counter_pair_or_process_context_invalid')
    require(block.get('energy_admission') == admission, 'Combined energy admission differs')
    for snapshot in (block.get('resource_before'),block.get('resource_after')):
        require(isinstance(snapshot,dict), 'Missing boundary resource snapshot')
    left,right = block['resource_before'],block['resource_after']
    require(left.get('query_end_ns',start+1) <= block['energy_opening']['api_call_start_ns']
            and block['energy_closing']['api_call_end_ns'] <= right.get('query_start_ns',end-1),
            'Resource queries are not outside the counter/work boundary')
    return value,valid


def scientific_record(plan, record, manifest):
    """Audit actual raw observations beyond the frozen minimum admission schema."""
    if record.get('status') not in ('qualified','measured'):
        return dict(scientific_passed=False, energy_complete=False)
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
    require(codegen.get('reset',{}).get('num_warps') == 8, 'Unchanged reset must retain eight physical warps')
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
        probe = record.get('energy_counter_probe')
        support = record.get('counter_support_qualification',{})
        closing = support.get('closing')
        require(ec.reading_status(probe)['status'] == 'valid' and support.get('status') == 'valid'
                and support.get('opening') == probe and ec.reading_status(closing)['status'] == 'valid'
                and probe.get('field_id') == closing.get('field_id') == 83
                and ec.delta_mj(probe,closing)['status'] == 'valid'
                and type(closing.get('timestamp_us')) is int and closing['timestamp_us'] > probe['timestamp_us']
                and support.get('closing_status') == ec.reading_status(closing), 'Pilot counter support did not qualify')
        measure_observation(support.get('work',{}),plan['pilot']['counter_probe_bursts'])
        require(all(support.get(n) == support['work'].get(n) for n in
            ('replay_bursts','graph_replays','reset_calls','norm_calls','normalized_rows')), 'Pilot support summary/work counters differ')
        for name in ('pre_validation','post_validation'):
            references.add(validation_observation(support.get(name),1,sources)); checks += 1
    else:
        for period in record['periods']:
            for observed in (period.get('pre_validation'),period.get('validation')):
                references.add(validation_observation(observed,record['pool'],sources)); checks += 1
            measure_observation(period,period['replay_bursts'])
            _,valid = energy_observation(period)
            require(valid, 'Measured unit contains inadmissible energy evidence')
    require(len(references) == 1, 'Fresh C reference outputs changed within this seed/unit')
    complete = record['mode'] == 'timing' and all(energy_observation(p)[1] for p in record['periods'])
    return dict(scientific_passed=True, energy_complete=complete, exactness_observations=checks,
                reference_outputs_sha256=list(next(iter(references))), post_capture_free_bytes=resources['after_all_capture']['free_bytes'])


def audit_config(config):
    """Historical local declarations are metadata; actual reads use Reader roots."""
    c.exact_keys(config,('schema_version','reviewed','review_url','host','local','remote','runtime_environment'),'config')
    require(type(config['schema_version']) is int and config['schema_version'] == 1 and config['reviewed'] is True
        and config['host'] == c.HOST and str(config['review_url']).startswith('https://github.com/hyscodebase/h100-rmsnorm-lab/'),
        'Unreviewed/different runtime config')
    c.exact_keys(config['local'],(*c.EVIDENCE_NAMES,'source_identity','timing_pin','pilot_record','state_dir','results_dir'),'local config')
    for name,value in config['local'].items():
        if name in ('timing_pin','pilot_record') and value is None: continue
        require(Path(c.clean_text(value,'historical '+name)).is_absolute() and 'REPLACE' not in value,
            'Historical local declarations must be explicit absolute paths')
    c.exact_keys(config['remote'],('lab','primary_prefix','cuda_prefix','upstream_source','extension',*c.EVIDENCE_NAMES,'timing_pin','output_dir'),'remote config')
    for name,value in config['remote'].items():
        if name == 'timing_pin' and value is None: continue
        c.remote_path(value,name)
        require('REPLACE' not in value, 'Unfilled remote config declaration')
    remote = config['remote']
    require(remote['lab'] == c.LAB and remote['primary_prefix'] == c.PRIMARY
        and config['runtime_environment'] == c.expected_environment(remote), 'Historical lab/primary/environment differs')
    output = c.PurePosixPath(remote['output_dir'])
    require(output.is_relative_to(c.DATA/'qualification') and output != c.DATA/'qualification', 'Remote output is not a dedicated child')
    require(c.PurePosixPath(remote['extension']).name.startswith('_C_stable_libtorch') and remote['extension'].endswith('.so'),
        'Historical loading ELF path differs')
    return config


def audit_stage(reader, plan, inputs, stage_dir, config_path, canonical_dir, stage):
    stage_dir, canonical_dir = reader.path(stage_dir), reader.path(canonical_dir)
    attempts = stage_dir/'attempts'
    if not (stage_dir/'binding.json').exists():
        require(not attempts.exists() or not any(attempts.iterdir()), 'Attempts without immutable stage binding')
        require(not canonical_dir.exists() or not any(canonical_dir.iterdir()), 'Canonical records without stage binding')
        return dict(state='pending',accepted_units=0,successful_units=0,planned_units=len(c.jobs(plan,stage)),attempts=[]), {}
    binding, config_bytes = reader.json(stage_dir/'binding.json'), reader.read(config_path)
    config = audit_config(strict_json(config_bytes))
    unsigned = {n:v for n,v in binding.items() if n != 'binding_sha256'}
    require(binding.get('binding_sha256') == k.sha(k.canonical(unsigned))
            and binding.get('config_sha256') == k.sha(config_bytes)
            and binding.get('stage') == stage and binding.get('study_id') == plan['study_id'], 'Stage binding/config digest differs')
    require(binding.get('qualification_revision') == inputs['pin']['qualification_revision']
            and binding.get('controller') == inputs['pin']['controller']
            and binding.get('dependency_controller') == inputs['objects']['source_pin']['controller']
            and binding.get('source_files') == inputs['source_files']
            and binding.get('plan_sha256') == inputs['plan_sha256']
            and binding.get('coordinator_sha256') == inputs['pin']['controller']['experiments/current-four-energy-p1/campaign.py'], 'Stage source-controller binding differs')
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
        row.update(mode=job[0],pool=job[1],seed=job[2],status=record['status'],admitted=True,**audit)
        records[job] = record
        ordered.append((datetime.fromisoformat(record['started_utc']).timestamp(),job))
    expected_files = {c.key(*job)+'.json' for job in records}
    require(not canonical_dir.exists() or {p.name for p in canonical_dir.iterdir()} == expected_files, 'Orphan canonical record')
    expected_jobs = c.jobs(plan,stage)
    observed_jobs = [job for _,job in sorted(ordered)]
    require(observed_jobs == expected_jobs[:len(observed_jobs)], 'Observed unit chronology differs from registered queue')
    terminal = [job for job in observed_jobs if records[job]['status'] in ('numerical_rejection','energy_inconclusive')]
    require(not terminal or (len(terminal) == 1 and terminal[0] == observed_jobs[-1]),
            'A unit ran after a queue-stopping negative/inconclusive outcome')
    failed = any(row['phase'] != 'accepted' for row in rows)
    negative = any(r['status'] == 'numerical_rejection' for r in records.values())
    inconclusive = any(r['status'] == 'energy_inconclusive' for r in records.values())
    state = 'review_required' if failed else 'energy_inconclusive' if inconclusive else 'numerical_rejection' if negative else 'complete' if len(records) == len(expected_jobs) else 'collecting'
    return dict(state=state,accepted_units=len(records),successful_units=sum(r['gate_passed'] is True for r in records.values()),
                planned_units=len(expected_jobs),attempts=rows,binding_sha256=binding['binding_sha256']),records


def observed_period_rows(record):
    """Preserve timing observations from unsuccessful units without admitting them."""
    rows = []
    for container in ('periods','ineligible_period_observations'):
        for period in record.get(container,[]):
            row = dict(mode=record.get('mode'),pool=record.get('pool'),seed=record.get('seed'),
                unit_status=record.get('status'),unit_admitted=record.get('status') == 'measured',
                container=container,index=period.get('index'),backend=period.get('backend'),
                work_performed=period.get('work_performed'),energy_admission=period.get('energy_admission'),
                energy=period.get('energy'),energy_opening=period.get('energy_opening'),energy_closing=period.get('energy_closing'),
                resource_before=period.get('resource_before'),resource_after=period.get('resource_after'),
                observer_pid=period.get('observer_pid'),work_start_ns=period.get('work_start_ns'),work_end_ns=period.get('work_end_ns'),
                **{n:period.get(n) for n in ('replay_bursts','graph_replays','reset_calls','norm_calls','normalized_rows','modeled_xr_bytes',
                    'wall_seconds','cuda_event_seconds','calling_thread_cpu_ns','process_cpu_ns','period_start_monotonic_seconds',
                    'period_end_monotonic_seconds','period_start_unix_time_seconds','period_end_unix_time_seconds')})
            for clock,label in (('wall_seconds','wall_calls_per_second'),('cuda_event_seconds','cuda_calls_per_second')):
                row[label] = (period['norm_calls']/period[clock]) if finite(period.get(clock),positive=True) and finite(period.get('norm_calls'),positive=True) else None
            rows.append(row)
    return rows


def paired_rows(plan, records):
    primary,periods = [],[]
    require(plan['tensor']['pool_sizes'] == [1], 'Energy comparison is P1 only')
    for seed in plan['timing']['heldout_seeds']:
        record = records.get(('timing',1,seed))
        complete = bool(record and record.get('status') == 'measured')
        row = dict(pool=1,seed=seed,complete=complete,energy_complete=False,
            wall_ratio_B_over_A=None,cuda_ratio_B_over_A=None,gross_energy_ratio_B_over_A=None,
            gross_energy_saving_fraction=None,sensitivity_energy_saving_lower_fraction=None,
            sensitivity_evaluable=False,throughput_floor_passed=False,sensitivity_floor_passed=False)
        if record:
            periods.extend(observed_period_rows(record))
        if complete:
            require(record.get('gate_passed') is True and record.get('supervisor_closed') is True,
                'Measured energy unit must be positively closed')
            require(len(record.get('periods',[])) == 4, 'Four measured energy periods required')
            values = {}
            for backend in 'AB':
                blocks = [p for p in record['periods'] if p.get('backend') == backend]
                require(len(blocks) == 2, 'Two measured periods per backend required')
                energies = []
                for block in blocks:
                    require(type(block.get('normalized_rows')) is int and block['normalized_rows'] > 0
                        and finite(block.get('norm_calls'),positive=True) and finite(block.get('wall_seconds'),positive=True)
                        and finite(block.get('cuda_event_seconds'),positive=True), 'Energy normalization/rate denominator invalid')
                    energy,valid = energy_observation(block)
                    require(valid, 'Measured primary energy unit contains an inadmissible endpoint/context')
                    energies.append(energy)
                normalized = sum(p['normalized_rows'] for p in blocks)
                wall = statistics.median(p['norm_calls']/p['wall_seconds'] for p in blocks)
                cuda = statistics.median(p['norm_calls']/p['cuda_event_seconds'] for p in blocks)
                gross = sum(e['sensitivity']['gross_gpu_energy_j'] for e in energies)/normalized
                lower = sum(e['sensitivity']['work_energy_lower_j'] for e in energies)/normalized
                upper = sum(e['sensitivity']['work_energy_upper_j'] for e in energies)/normalized
                values[backend] = dict(wall=wall,cuda=cuda,gross=gross,lower=lower,upper=upper)
                row.update({backend+'_wall_calls_per_second':wall,backend+'_cuda_calls_per_second':cuda,
                    backend+'_gross_gpu_j_per_row':gross,backend+'_sensitivity_lower_j_per_row':lower,
                    backend+'_sensitivity_upper_j_per_row':upper,
                    backend+'_calling_thread_cpu_ns_per_row':sum(p['calling_thread_cpu_ns'] for p in blocks)/normalized})
            evaluable = values['A']['lower'] > 0
            saving = 1-values['B']['upper']/values['A']['lower'] if evaluable else None
            row.update(energy_complete=True,wall_ratio_B_over_A=values['B']['wall']/values['A']['wall'],
                cuda_ratio_B_over_A=values['B']['cuda']/values['A']['cuda'],
                gross_energy_ratio_B_over_A=values['B']['gross']/values['A']['gross'],
                gross_energy_saving_fraction=1-values['B']['gross']/values['A']['gross'],
                sensitivity_energy_saving_lower_fraction=saving,sensitivity_evaluable=evaluable,
                backend_order=''.join(p['backend'] for p in record['periods']),started_utc=record.get('started_utc'),
                post_capture_free_bytes=record.get('resources',{}).get('after_all_capture',{}).get('free_bytes'),
                source_hashes=record.get('immutable_source_hashes'),
                throughput_floor_passed=values['B']['wall']/values['A']['wall'] >= .995 and values['B']['cuda']/values['A']['cuda'] >= .995,
                sensitivity_floor_passed=evaluable and saving >= .015)
        primary.append(row)
    complete = len(primary) == 6 and all(r['complete'] for r in primary)
    exact = complete and all(all(records['timing',1,r['seed']].get('validation',{}).get(n) is True for n in
        ('active_pool_outputs_bit_exact','reference_outputs_bit_exact','source_hashes_stable','source_pointers_stable','graph_topology_valid')) for r in primary)
    headroom = complete and all((r.get('post_capture_free_bytes') or 0) >= 4*GIB for r in primary)
    recommendation = dict(pool=1,complete_six_seed_coverage=complete,all_exact=bool(exact),headroom_passed=bool(headroom),
        all_six_energy_complete=complete and all(r['energy_complete'] for r in primary),
        all_six_wall_and_cuda_at_least_0_995=complete and all(r['throughput_floor_passed'] for r in primary),
        all_six_sensitivity_saving_at_least_0_015=complete and all(r['sensitivity_floor_passed'] for r in primary),
        eligible=bool(complete and exact and headroom and all(r['throughput_floor_passed'] and r['sensitivity_floor_passed'] for r in primary)),
        criterion='Chosen operational criterion under the prespecified 1000 W boundary-padding sensitivity assumption; not sensor accuracy or a confidence interval')
    return primary,periods,[],[recommendation]


def csv_bytes(rows):
    if not rows: return b''
    fields = list(dict.fromkeys(name for row in rows for name in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows({name:k.canonical(value).decode() if isinstance(value,(dict,list)) else value
                      for name,value in row.items()} for row in rows)
    return stream.getvalue().encode()


def observed_work(records):
    """Known completed replay work, including stopped units; never a total GPU-call claim."""
    rows = []
    for job,record in records.items():
        blocks = []
        for container in ('periods','ineligible_period_observations'):
            blocks += [(container+'['+str(i)+']',block) for i,block in enumerate(record.get(container,[]))]
        for condition in record.get('pilot_conditions',[]):
            blocks += [('pilot_'+str(condition.get('backend'))+'['+str(i)+']',block)
                       for i,block in enumerate(condition.get('samples',[]))]
        support = record.get('counter_support_qualification',{}).get('work')
        if isinstance(support,dict): blocks.append(('counter_support',support))
        error = record.get('active_period',{}).get('measurement_error_observation')
        if isinstance(error,dict): blocks.append(('active_period_error',error))
        for label,block in blocks:
            bursts = block.get('bursts',block.get('completed_bursts',[]))
            require(isinstance(bursts,list), 'Observed completed burst list malformed')
            require(all(isinstance(b,dict) and b.get('index') == i and b.get('graph_replays') == 8
                and finite(b.get('cuda_event_seconds'),positive=True) for i,b in enumerate(bursts)),
                'Observed completed burst counters/durations malformed')
            count = len(bursts)
            rows.append(dict(mode=job[0],pool=job[1],seed=job[2],unit_status=record.get('status'),observation=label,
                unit_admitted=record.get('status') in ('qualified','measured'),work_performed=block.get('work_performed'),
                completed_bursts=count,known_completed_graph_replays=count*8,
                known_completed_norm_calls=count*8*1152,known_completed_reset_calls=count*8*1152,
                known_completed_normalized_rows=count*8*1152*2048,
                completed_cuda_event_seconds=sum(b['cuda_event_seconds'] for b in bursts),
                observed_wall_seconds=block.get('wall_seconds'),error=block.get('error'),
                scope='Completed replay bursts only; setup/capture/validation, partial in-flight bursts and unconfirmed transport work are not counted'))
    return rows


def build(root=ROOT, result=RESULT, transport=None, pilot_config=None, timing_config=None, collected=None, stage='all', preserved_state=None):
    require(stage in ('all','pilot'), 'Unsupported audit stage')
    reader = Reader(root)
    result = reader.path(result).relative_to(reader.root)
    transport = Path(transport) if transport is not None else result/'transport'
    collected = Path(collected) if collected is not None else result/'collected'
    plan,inputs = source_inputs(reader,result)
    stages,records = {},{}
    for name,config in (('pilot',pilot_config),('timing',timing_config)):
        if stage == 'pilot' and name == 'timing':
            stages[name] = dict(state='not_audited',accepted_units=0,successful_units=0,planned_units=6,attempts=[])
            continue
        stages[name],found = audit_stage(reader,plan,inputs,transport/name,
            Path(config) if config else transport/name/'campaign-config.json',collected/name/'records',name)
        records.update(found)
    primary,periods,_,recommendations = paired_rows(plan,records)
    pilots = [r for r in records.values() if r['mode'] == 'pilot']
    pilot_rows,support_rows,unit_rows,endpoints,resources = [],[],[],[],[]
    for job,record in sorted(records.items(),key=lambda item:(item[0][0],item[0][2])):
        unit_rows.append(dict(mode=job[0],pool=job[1],seed=job[2],status=record['status'],gate_passed=record['gate_passed'],
            energy_admitted=record.get('energy_admitted'),supervisor_closed=record['supervisor_closed'],
            started_utc=record['started_utc'],finished_utc=record['finished_utc'],source_revision=inputs['pin']['qualification_revision'],
            rejection_stage=record.get('rejection_stage'),inconclusive_reason=record.get('inconclusive_reason'),
            error=record.get('error',record.get('counter_initialization_error')),observed_periods=len(record.get('periods',[])),
            ineligible_period_observations=len(record.get('ineligible_period_observations',[]))))
        for condition in record.get('pilot_conditions',[]):
            for sample in condition.get('samples',[]):
                pilot_rows.append(dict(backend=condition['backend'],pool=condition['pool'],index=sample['index'],
                    replay_count=sample['replay_count'],wall_seconds=sample['wall_seconds'],cuda_event_seconds=sample['cuda_event_seconds'],
                    graph_replays=sample.get('graph_replays'),reset_calls=sample.get('reset_calls'),norm_calls=sample.get('norm_calls'),
                    admitted=record['status']=='qualified'))
        if record.get('counter_support_qualification'):
            support_rows.append(dict(seed=job[2],unit_status=record['status'],support=record['counter_support_qualification']))
    for period in periods:
        common = {n:period[n] for n in ('pool','seed','index','backend','unit_status','unit_admitted','container')}
        for side in ('opening','closing'):
            value = period.get('energy_'+side)
            if isinstance(value,dict): endpoints.append(dict(**common,side=side,**value))
        for side in ('before','after'):
            value = period.get('resource_'+side)
            if isinstance(value,dict): resources.append(dict(**common,side=side,**value))
    work = observed_work(records)
    successful_timings = sum(r.get('status') == 'measured' for r in records.values())
    admitted = [p for p in periods if p['unit_admitted']]
    dataset = 'complete' if (stages['pilot']['state'] == 'complete' and len(pilots) == 1
        and pilots[0]['status'] == 'qualified' and stages['timing']['state'] == 'complete' and successful_timings == 6) else 'collecting'
    statuses = {s['state'] for s in stages.values()}
    if 'energy_inconclusive' in statuses: dataset = 'energy_inconclusive'
    if 'numerical_rejection' in statuses: dataset = 'numerical_rejection'
    if 'review_required' in statuses: dataset = 'review_required'
    if dataset == 'collecting' and (reader.path(transport/'PAUSED').exists() or preserved_state == 'paused'): dataset = 'paused'
    if dataset != 'complete':
        for item in recommendations: item.update(eligible=False,blocked_by_dataset_state=dataset)
    for path in (Path(__file__),Path(__file__).with_name('test_report.py')):
        if path.is_relative_to(reader.root) and path.exists(): reader.read(path)
    summary = dict(schema_version=1,study_id=plan['study_id'],dataset_state=dataset,registered=plan['registered'],audit_stage=stage,
        pilot_state=stages['pilot']['state'],timing_state=stages['timing']['state'],stages=stages,
        observed_pilot_units=len(pilots),successful_pilot_units=sum(r['status']=='qualified' for r in pilots),
        registered_timing_units=6,successful_timing_units=successful_timings,registered_periods=24,
        observed_periods=len(periods),observed_admitted_periods=len(admitted),
        unit_outcomes={status:sum(r.get('status') == status for r in records.values()) for status in sorted({r.get('status') for r in records.values()})},
        total_admitted_cuda_event_seconds=sum(p['cuda_event_seconds'] for p in admitted),
        total_admitted_period_wall_seconds=sum(p['wall_seconds'] for p in admitted),
        known_completed_replay_work=dict(completed_bursts=sum(w['completed_bursts'] for w in work),
            graph_replays=sum(w['known_completed_graph_replays'] for w in work),
            norm_calls=sum(w['known_completed_norm_calls'] for w in work),reset_calls=sum(w['known_completed_reset_calls'] for w in work),
            normalized_rows=sum(w['known_completed_normalized_rows'] for w in work),
            cuda_event_seconds=sum(w['completed_cuda_event_seconds'] for w in work),
            scope='Known completed replay bursts from closed records, including inconclusive units; not total GPU calls or continuous occupancy'),
        calibration=calibration(pilots[0]['pilot_conditions']) if pilots and pilots[0]['status']=='qualified' else None,
        recommendations=recommendations,primary_energy_counter_field_id=83,continuous_session_utilization_claim=False,
        hardware_performance_counter_collection=False,cross_study_causal_warp_count_claim=False,
        method=dict(rates='Per backend median of two period norm_calls/actual duration, then B/A within each seed',
            energy='Sum of two backend period GPU-wide joules divided by sum of actual normalized rows',
            sensitivity='1 - (sum B upper J / sum B rows) / (sum A lower J / sum A rows); 1000 W boundary-padding sensitivity assumption only',
            criterion='All six seeds require wall and event ratios >=0.995 and sensitivity saving lower fraction >=0.015, exactness and fixed headroom',
            cpu='Calling-thread replay loop including inter-burst bookkeeping; counter/resource queries, validation and checkpoint excluded',
            resources='Boundary point observations only; no continuous NVML coverage, period averages or session utilization',
            scope=plan['scope'],uncertainty='Descriptive six matched seeds on one H100; no confidence interval, sensor-accuracy guarantee or independent-device sample claim'),
        source=dict(qualification_revision=inputs['pin']['qualification_revision'],pipeline_pin_sha256=k.sha(inputs['raw']['pipeline_pin']),
            plan_sha256=inputs['plan_sha256'],eligibility_sha256=inputs['public_proof']['eligibility_sha256'],
            manifest_sha256=k.sha(inputs['raw']['build_manifest']),extension_sha256=plan['operator']['extension_sha256'],
            candidate_codegen_identity=plan['registration']['qualified_candidate_codegen'],
            prerequisite_summary_sha256=plan['registration']['prior_ablation_summary_sha256'],
            prior_pipeline_summary_sha256=plan['registration']['prior_pipeline_summary_sha256'],
            prior_pipeline_publication_revision=plan['registration']['prior_pipeline_publication_revision'],
            prior_pipeline_gate=inputs['prior_pipeline']['gate'],controller=inputs['pin']['controller'],
            verification_scope='Offline local original bytes versus registered publication hashes and all declared parent inputs; no Git, SSH, rebuild or runtime execution'),
        inputs_sha256=dict(sorted(reader.inventory.items())))
    prose = '# P1 current-C versus four-physical candidate: field83 energy comparison\n\n'
    prose += f"State: **{dataset}**. Closed qualified pilot: {summary['successful_pilot_units']}/1; successful held-out units: {successful_timings}/6; admitted periods: {len(admitted)}/24; all retained period observations: {len(periods)}.\n\n"
    prose += 'A is unchanged current C and B is the independently qualified four-physical candidate. This is one H100, P1, BF16 2048x4096, 1152 reset-plus-normalization pairs per graph and fixed R8 work, with four output pools totaling 72 GiB. It is not isolated operator or serving-engine energy.\n\n'
    prose += 'The primary energy is the device-wide cumulative NVML field83 mJ delta. Each seed uses sum joules / sum actual normalized rows over its two periods per backend. The chosen criterion requires wall and CUDA-event B/A >=0.995 and a conservative sensitivity saving >=1.5% in all six seeds, exact outputs and frozen headroom.\n\n'
    prose += 'The sensitivity calculation assumes 1000 W for timestamp-boundary padding: 1-(B upper J/row)/(A lower J/row). This is an explicit sensitivity assumption, not a sensor accuracy guarantee or physical integration bound. Raw field timestamps, API envelopes, clock sandwiches and before/after process inventories are preserved separately. Resource snapshots are point observations, not continuous utilization or power averages.\n\n'
    prose += '| Seed | Complete | Wall B/A | CUDA B/A | Gross energy saving | Sensitivity saving lower |\n|---:|---|---:|---:|---:|---:|\n'
    for row in primary:
        def shown(value,percent=False):
            return 'pending' if value is None else (f'{100*value:.3f}%' if percent else f'{value:.6f}')
        prose += f"| {row['seed']} | {row['complete']} | {shown(row['wall_ratio_B_over_A'])} | {shown(row['cuda_ratio_B_over_A'])} | {shown(row['gross_energy_saving_fraction'],True)} | {shown(row['sensitivity_energy_saving_lower_fraction'],True)} |\n"
    prose += '\nMissing, numerical-negative, energy-inconclusive and transport-uncertain observations remain visible. An inconclusive counter/process/timestamp result stops the queue without an automatic retry. Completed burst work in stopped units is counted separately from admitted primary energy; no zero-GPU-call claim is inferred from a missing checkpoint. No independent sample, confidence interval, measured DRAM bandwidth or cross-study causal warp claim is made.\n'
    outputs = {'summary.json':k.canonical(summary)+b'\n','REPORT.md':prose.encode(),
        'primary.csv':csv_bytes(primary),'periods.csv':csv_bytes(periods),'admitted-periods.csv':csv_bytes(admitted),
        'energy-endpoints.csv':csv_bytes(endpoints),'resources.csv':csv_bytes(resources),'pilot.csv':csv_bytes(pilot_rows),
        'counter-support.csv':csv_bytes(support_rows),'observed-work.csv':csv_bytes(work),'units.csv':csv_bytes(unit_rows)}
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
        prior_reader = Reader(args.root)
        target = prior_reader.path(args.results)
        preserved = prior_reader.json(target/'summary.json').get('dataset_state') if args.verify and (target/'summary.json').is_file() else None
        summary,outputs = build(args.root,args.results,args.transport,args.pilot_config,args.timing_config,args.collected,args.stage,preserved)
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
