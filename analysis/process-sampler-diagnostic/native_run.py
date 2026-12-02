"""Bounded native-only sampler qualification; never admits performance data."""
import argparse,json,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/process-sampler-diagnostic';BASE=ROOT/'results/process-sampler-diagnostic'
sys.path.insert(0,str(ROOT/NS));import campaign as c
k=c.k

def prepare():
    plan=k.load_plan();k.require_registered(plan);k.verify_positive_prerequisite(plan)
    config_path=ROOT/NS/'reviewed-native-config.json';config,raw=c.load_config(config_path)
    pin_path=Path(config['local']['pipeline_pin']);identity=k.pipeline_pin_identity(plan,pin_path);pin=json.loads(pin_path.read_bytes())
    prior=json.loads(Path(config['local']['source_pin']).read_bytes());source=json.loads(Path(config['local']['source_identity']).read_bytes());source=source.get('source_identity',source)
    files={name:descriptor['sha256'] for category in ('candidate','fixture_origins') for name,descriptor in source[category]['sources'].items()}
    if any(k.sha((ROOT/name).read_bytes())!=digest for name,digest in (prior['controller']|files).items()):raise ValueError('Original source bytes changed')
    preflight=json.loads((BASE/'preflight/native-CURRENT.json').read_bytes())
    if (preflight.get('status')!='pass' or preflight.get('cpu_returncode')!=0 or preflight.get('gpu_execution') is not False
        or preflight.get('public_proof',{}).get('capability_scope')!='sampler_native'
        or preflight['public_proof']['pipeline_pin_sha256']!=identity['pipeline_pin_sha256']):raise ValueError('Actual S1 Linux/source/native-only prepared proof required')
    remote=config['remote'];paths={name:remote[name] for name in c.EVIDENCE_NAMES};paths.update(upstream_source=remote['upstream_source'],extension=remote['extension'])
    binding=k.sha(k.canonical(dict(mode='sampler-native',pin_sha256=identity['pipeline_pin_sha256'],configuration_sha256=k.sha(raw),actual_preflight_sha256=k.sha((BASE/'preflight/native-CURRENT.json').read_bytes()))))
    request=dict(lab=c.LAB,python=c.PRIMARY+'/bin/python',mode='sampler-native',pool=None,seed=7900,cli_paths=paths,
        input_files={remote[name]:k.sha(Path(config['local'][name]).read_bytes()) for name in c.EVIDENCE_NAMES},
        unit_dir=remote['output_dir']+'/sampler-native-s7900',controller=pin['controller'],dependency_controller=prior['controller'],
        source_files=files,binding_sha256=binding,environment=config['runtime_environment'],
        outer_timeout_seconds=plan['maximum_unit_seconds']+plan['cleanup_grace_seconds']+30,max_member=c.MAX_MEMBER,max_archive=c.MAX_ARCHIVE)
    return plan,config,pin,preflight,request

def run():
    plan,config,pin,preflight,request=prepare();state=ROOT/'.lab/process-sampler-diagnostic/native-attempt'
    with c.local_lock(state):
        capture=state/('attempt-'+str(uuid.uuid4()));capture.mkdir()
        c.write_json(capture/'request.json',request);result=c.ssh_unit(request,config,capture_dir=capture)
        for source,data in (('ssh.stdout.tar.gz',result['stdout']),('ssh.stderr',result['stderr'])):c.atomic(capture/source,data)
        c.write_json(capture/'ssh.json',{name:result[name] for name in ('returncode','timed_out')})
        for path in capture.rglob('*'):
            if path.is_file():c.atomic(BASE/'native-transport'/capture.name/path.relative_to(capture),path.read_bytes())
        if result['returncode']!=0 or result['timed_out']:raise ValueError('Native-only SSH failure retained; no retry')
        k.pipeline_pin_identity(plan,Path(config['local']['pipeline_pin']))
        files=c.unpack(result['stdout'])
        for name,data in files.items():c.atomic(capture/'downloaded'/name,data)
        for path in capture.rglob('*'):
            if path.is_file():c.atomic(BASE/'native-transport'/capture.name/path.relative_to(capture),path.read_bytes())
        record=json.loads(files['record.json']);transport=json.loads(files['transport.json'])
        wanted=dict(mode='sampler-native',pool=None,seed=7900,study_id=plan['study_id'],status='sampler_qualified',gate_passed=True,
            native_sampler_qualified=True,gpu_work_started=False,supervisor_closed=True,supervisor_returncode=0)
        if (any(record.get(name)!=value for name,value in wanted.items()) or transport.get('cli_returncode')!=0
            or transport.get('timed_out') is not False or transport.get('binding_sha256')!=request['binding_sha256']
            or record.get('public_proof')!=preflight['public_proof'] or record.get('native_sampler_source_controller')!=pin['controller']):
            raise ValueError('Native-only unit failed or source/ownership differs; raw files retained without admission')
        target=BASE/'native-qualification'
        if target.exists():raise ValueError('Preserve existing native qualification; no overwrite/retry')
        artifacts=record.get('compiled_artifacts',{});expected={'record.json','transport.json','cli.stdout','cli.stderr'}
        for name,descriptor in artifacts.items():
            if Path(name).name!=name or name in ('','.','..') or '\\' in name:raise ValueError('Unsafe native artifact')
            member='record-artifacts/'+name;expected.add(member)
            if descriptor!=dict(path=request['unit_dir']+'/'+member,sha256=k.sha(files[member])):raise ValueError('Native artifact path/hash differs')
        if set(files)!=expected:raise ValueError('Unexpected/missing native transport members')
        c.atomic(target/'record.json',files['record.json']);c.atomic(target/'PIPELINE_PIN.json',Path(config['local']['pipeline_pin']).read_bytes())
        c.atomic(target/'REGISTERED_PLAN.json',k.PLAN_PATH.read_bytes())
        for name in artifacts:c.atomic(target/'artifacts'/name,files['record-artifacts/'+name])
        print(json.dumps(dict(status='native_raw_retained_pending_publication_and_byte_validation',record_sha256=k.sha(files['record.json']),capture=str(capture),gpu_execution=False)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');a=p.parse_args()
    try:
        if a.run:run()
        else:
            _,_,_,_,request=prepare();print(json.dumps(dict(status='ready_native_only',request=request)))
    except (ValueError,OSError,KeyError) as exc:print(json.dumps(dict(status='refused',type=type(exc).__name__,reason=str(exc))));raise SystemExit(1)
