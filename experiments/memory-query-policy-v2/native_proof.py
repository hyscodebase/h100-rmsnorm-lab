"""Retained-byte native qualification gate; no native/device/process execution."""
import copy,hashlib,json,math,re
from pathlib import Path
import sampler_metrics,stream_contract

PLAN='experiments/memory-query-policy-v2/plan.json'
NATIVE='results/memory-query-policy-v2/native-qualification'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def normalized_plan(plan):
    value=copy.deepcopy(plan);spec=value['sampler_diagnostic']
    spec['native_qualification_sha256']=None;spec['native_qualification_publication_revision']=None
    return value


def safe_read(root,name):
    root=Path(root).resolve();relative=Path(name)
    require(not relative.is_absolute() and '..' not in relative.parts,'Unsafe qualification path')
    path=root/relative
    require(path.resolve().is_relative_to(root),'Qualification path escaped root')
    for ancestor in (path,*path.parents):
        if ancestor==root:break
        require(not ancestor.is_symlink(),'Symlink qualification evidence unsupported')
    require(path.is_file() and path.stat().st_size<=512*(1<<20),'Missing or oversized qualification evidence')
    return path.read_bytes()


def closed_midpoint(plan,root,*,published=None,read=None):
    read=read or (lambda name:safe_read(root,name));prior=plan['sampler_diagnostic']['preceding_midpoint']
    require(prior.get('path')=='results/packing-midpoint-continuation/summary.json','Wrong preceding study path')
    require(re.fullmatch('[a-f0-9]{64}',str(prior.get('sha256'))) and re.fullmatch('[a-f0-9]{40}',str(prior.get('publication_revision'))),'Complete midpoint publication not bound')
    raw=read(prior['path']);require(sha(raw)==prior['sha256'],'Preceding midpoint bytes changed')
    if published:require(published(prior['publication_revision'],prior['path'])==raw,'Preceding midpoint literal publication changed')
    summary=stream_contract.strict_json(raw)
    require(summary.get('study_id')=='paired-midpoint-four-two-packing-20261201' and summary.get('dataset_state')=='complete'
        and summary.get('registered') is True and summary.get('successful_timing_units')==18
        and summary.get('observed_admitted_periods')==144,'Preceding midpoint is not fully closed')
    require(summary.get('source',{}).get('qualification_revision')=='80b14a0a244599e67aef76ce7b9e55c7c7c9fdcf'
        and summary.get('source',{}).get('pipeline_pin_sha256')=='9dc2d2cc3092ae8c9ff2a11fd0a806a79a808ad8a932f23e747fd3079ecceadf','Preceding midpoint identity changed')
    inventory=summary.get('inputs_sha256',{});require(bool(inventory),'Missing preceding input inventory')
    for name,digest in inventory.items():require(sha(read(name))==digest,'Preceding retained input changed: '+name)
    diagnostic=closed_diagnostic(plan,root,published=published,read=read)
    return dict(summary_sha256=sha(raw),publication_revision=prior['publication_revision'],retained_inputs=len(inventory),preceding_diagnostic=diagnostic)


def closed_diagnostic(plan,root,*,published=None,read=None):
    read=read or (lambda name:safe_read(root,name));prior=plan['sampler_diagnostic']['preceding_diagnostic']
    require(prior.get('path')=='results/process-sampler-diagnostic/summary.json','Wrong preceding method diagnostic')
    require(re.fullmatch('[a-f0-9]{64}',str(prior.get('sha256'))) and re.fullmatch('[a-f0-9]{40}',str(prior.get('publication_revision'))),'Complete method diagnostic publication not bound')
    raw=read(prior['path']);require(sha(raw)==prior['sha256'],'Preceding method diagnostic bytes changed')
    if published:require(published(prior['publication_revision'],prior['path'])==raw,'Preceding method diagnostic literal publication changed')
    summary=stream_contract.strict_json(raw)
    require(summary.get('study_id')=='isolated-process-telemetry-diagnostic-20261201' and summary.get('registered') is True
        and summary.get('dataset_state')=='complete' and summary.get('successful_timing_units')==18
        and summary.get('observed_admitted_periods')==72,'Preceding method diagnostic is incomplete')
    require(summary.get('source',{}).get('qualification_revision')=='813878072ebde09a945ce2c4f84b73ff799eecf6'
        and summary.get('source',{}).get('pipeline_pin_sha256')=='7ebfc7da66104d28b4687ccfc419794069fee1bb3532b5e6c1c7849ed888ef81','Preceding method diagnostic identity differs')
    inventory=summary.get('inputs_sha256',{});require(bool(inventory),'Preceding method diagnostic inventory missing')
    for name,digest in inventory.items():require(sha(read(name))==digest,'Preceding method diagnostic retained input changed: '+name)
    return dict(summary_sha256=sha(raw),publication_revision=prior['publication_revision'],retained_inputs=len(inventory),scope='Complete collection required regardless of operational outcome')


def check(plan,root,controls,*,published=None,read=None):
    read=read or (lambda name:safe_read(root,name));spec=plan['sampler_diagnostic']
    name=spec.get('native_qualification_path');digest=spec.get('native_qualification_sha256');publication=spec.get('native_qualification_publication_revision')
    require(name==NATIVE+'/record.json' and re.fullmatch('[a-f0-9]{64}',str(digest))
        and re.fullmatch('[a-f0-9]{40}',str(publication)),'Closed published native qualification is required')
    raw=read(name);require(sha(raw)==digest,'Native qualification record changed')
    if published:require(published(publication,name)==raw,'Native qualification literal publication changed')
    record=stream_contract.strict_json(raw);proof=record.get('public_proof',{})
    require(record.get('study_id')==plan['study_id'] and record.get('mode')=='sampler-native'
        and record.get('status')=='sampler_qualified' and record.get('gate_passed') is True
        and record.get('native_sampler_qualified') is True and record.get('gpu_work_started') is False
        and record.get('supervisor_closed') is True and type(record.get('supervisor_returncode')) is int
        and record['supervisor_returncode']==0 and proof.get('capability_scope')=='sampler_native'
        and record.get('requested_gpu_uuid')==plan['registration']['required_gpu_uuid']
        and proof.get('extension_sha256')==plan['operator']['extension_sha256'],'Native qualification is not closed source-only success')
    pin_name=NATIVE+'/PIPELINE_PIN.json';pin_raw=read(pin_name);old_pin=stream_contract.strict_json(pin_raw)
    require(sha(pin_raw)==proof.get('pipeline_pin_sha256'),'Native source pin differs')
    if published:require(published(publication,pin_name)==pin_raw,'Native source pin literal publication differs')
    source=old_pin.get('controller',{});require(set(source)==set(controls) and source==record.get('native_sampler_source_controller'),'Native controller map differs')
    revision=old_pin.get('qualification_revision');require(re.fullmatch('[a-f0-9]{40}',str(revision)),'Native source revision missing')
    old_plan_raw=read(NATIVE+'/REGISTERED_PLAN.json');old_plan=stream_contract.strict_json(old_plan_raw)
    require(sha(old_plan_raw)==source.get(PLAN) and sha(old_plan_raw)==old_pin.get('plan_sha256'),'Native registration bytes differ')
    if published:require(published(revision,PLAN)==old_plan_raw,'Native literal registered source differs')
    require(normalized_plan(plan)==old_plan,'Only native-proof hash/publication metadata may change after qualification')
    require(sha(canonical(old_plan))==record.get('native_registration_plan_sha256')==proof.get('plan_sha256'),'Native semantic registration identity differs')
    for source_name,expected in source.items():
        if source_name!=PLAN:require(sha(read(source_name))==expected,'Native-qualified control changed: '+source_name)
    artifacts=record.get('compiled_artifacts',{});require(bool(artifacts),'Missing native raw artifacts')
    raw_artifacts={}
    for artifact,descriptor in artifacts.items():
        require(Path(artifact).name==artifact and artifact not in ('','.','..') and '\\' not in artifact,'Unsafe native artifact basename')
        data=read(NATIVE+'/artifacts/'+artifact);require(sha(data)==descriptor.get('sha256'),'Native raw artifact changed: '+artifact);raw_artifacts[artifact]=data
    methods=record.get('native_sampler_methods');require(isinstance(methods,list) and len(methods)==2,'Two native sampling methods required')
    by_method={row.get('backend'):row for row in methods}
    require(set(by_method)=={'A','B'},'Native profiles changed')
    worker=record.get('worker_pid');parent=record.get('native_sampler_parent_pid')
    require(type(worker) is int and worker>1 and type(parent) is int and parent>1,'Native parent identities missing')
    for backend,row in by_method.items():
        method=plan["sampler_diagnostic"][backend];profile=plan["sampler_diagnostic"]["profiles"][backend]
        require(row.get("method")==method and row.get("profile")==profile,"Native profile identity differs")
        observation=row['observation'];expected=dict(observation['expected_ready_identity']);receipt=observation['lifecycle_receipt']
        source_file='thread_adapter.py' if method=='same_process_thread' else 'sampler_entry.py'
        require(expected['method']==method and expected['sample_profile']==profile and expected['pipeline_pin_sha256']==sha(pin_raw)
            and expected['source_sha256']==source['experiments/memory-query-policy-v2/'+source_file],'Native ready source/method identity differs')
        require(expected['worker_pid']==(worker if method=='same_process_thread' else receipt.get('pid'))
            and expected['parent_pid']==(parent if method=='same_process_thread' else worker),'Native ready ownership differs')
        files=observation.get('raw_files',{});trace='snapshot-trace.jsonl' if method=='same_process_thread' else 'trace.jsonl'
        require(trace in files,'Native trace snapshot missing')
        for entry in files.values():
            require(entry.get('truncated') is False and entry.get('artifact') in raw_artifacts
                and sha(raw_artifacts[entry['artifact']])==entry.get('sha256'),'Native lifecycle raw snapshot differs')
        require('calls.jsonl' in files,'Native query profile lacks raw call log')
        if profile=='omit_memory_info':
            for line in raw_artifacts[files['calls.jsonl']['artifact']].splitlines():
                event=stream_contract.strict_json(line)
                require(event.get('function')!='nvmlDeviceGetMemoryInfo','Native omission profile invoked memory query')
        derived=sampler_metrics.classify(raw_artifacts[files[trace]['artifact']],receipt,
            observation['period_start_monotonic_seconds'],observation['period_end_monotonic_seconds'],expected)
        require(derived['lifecycle_qualified'] is True,'Native lifecycle was not qualified')
        points=derived['samples']+derived['out_of_window_samples']
        import query_coverage
        for point in points:query_coverage.validate_profile(point,profile)
        fields=('utilization_percent','power_watts','temperature_c')+(('memory_used_bytes',) if profile=='full_scalar' else ())
        require(bool(points) and all(p.get('status')=='valid' and query_coverage.common_valid(p) and all(sampler_metrics.finite(p.get(field)) and p[field]>=0
            for field in fields) and p['utilization_percent']<=100 for p in points),'Native scalar ABI points invalid')
    fixture=record.get('native_parent_death_fixture',{})
    require(fixture.get('qualified') is True and fixture.get('worker_pid')==worker and fixture.get('worker_returncode')==-9
        and fixture.get('group_cleanup_before_observation') is False and fixture.get('child_dead_observed') is True
        and fixture.get('child_waited_by_supervisor') is False and fixture.get('probe_stream_expected_unclosed') is True,'Native parent-only death observation is incomplete')
    clocks=[fixture.get(n) for n in ('owner_kill_monotonic_seconds','owner_waited_monotonic_seconds','observation_monotonic_seconds')]
    require(all(sampler_metrics.finite(t) for t in clocks) and clocks[0]<=clocks[1]<=clocks[2] and clocks[2]-clocks[1]<=3.2,'Native death observation clock bounds differ')
    before=fixture.get('child_before',{});after=fixture.get('child_after')
    require(before.get('parent_pid')==worker and before.get('process_group')==worker and before.get('state') not in ('Z','X','x'),'Probe was not live before owner kill')
    require(after is None or after.get('start_ticks')!=before.get('start_ticks') or after.get('state') in ('Z','X','x'),'Probe child death not observed')
    require({'trace.jsonl','calls.jsonl','stderr.log','OWNERSHIP.json'}.issubset(fixture.get('raw_files',{})),'Probe raw evidence incomplete')
    for entry in fixture['raw_files'].values():
        require(entry.get('truncated') is False and entry.get('artifact') in raw_artifacts
            and sha(raw_artifacts[entry['artifact']])==entry.get('sha256'),'Probe raw evidence changed')
    probe=record.get('native_parent_death_probe',{});child=fixture.get('child_pid')
    require(type(child) is int and child>1 and child==before.get('pid')==probe.get('child_pid')
        and probe.get('worker_pid')==worker and probe.get('child_before',{}).get('start_ticks')==before.get('start_ticks'),
        'Probe child identity differs from live observation')
    probe_trace=raw_artifacts[fixture['raw_files']['trace.jsonl']['artifact']]
    parsed_probe=stream_contract.parse(probe_trace,require_closed=False);ready=parsed_probe['ready']
    require(parsed_probe['closed'] is None and ready==probe.get('ready')
        and ready.get('status')=='initialized' and ready.get('worker_pid')==child and ready.get('parent_pid')==worker
        and ready.get('method')=='independent_process' and ready.get('pipeline_pin_sha256')==sha(pin_raw)
        and ready.get('source_sha256')==source['experiments/memory-query-policy-v2/sampler_entry.py']
        and ready.get('parent_guard',{}).get('linux_parent_death_signal')==9
        and sampler_metrics.finite(ready.get('ready_monotonic_seconds')) and ready['ready_monotonic_seconds']<=clocks[0],
        'Probe retained READY/guard/source evidence differs')
    ownership=stream_contract.strict_json(raw_artifacts[fixture['raw_files']['OWNERSHIP.json']['artifact']])
    require(ownership.get('pid')==child and ownership.get('parent_pid')==worker
        and ownership.get('source_sha256')==ready['source_sha256'],'Probe retained ownership differs')
    environment=record.get('native_sampler_environment',{})
    require(environment.get('pointer_bytes')==8 and environment.get('memory_struct_bytes')==24 and environment.get('utilization_struct_bytes')==8,'Native scalar layout differs')
    return dict(record_sha256=sha(raw),publication_revision=publication,native_source_revision=revision,
        native_source_pin_sha256=sha(pin_raw),scope='Retained source/native sampler qualification; no new native/GPU execution or independent review')
