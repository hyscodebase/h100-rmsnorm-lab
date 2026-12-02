"""Owned native worker death probe; no real native proof exists yet.

The public supervisor kills only its actual Popen worker and observes its
already-guarded sampler before any group cleanup. No artificial parent is used.
"""
from datetime import datetime,timezone
import hashlib,json,os,signal,subprocess,time
from pathlib import Path
import gpu_lock,protocol


def parse_stat(pid,raw):
    if type(pid) is not int or pid<=1 or len(raw)>16384:raise ValueError('Bounded owned PID stat required')
    prefix,tail=raw.decode().rsplit(')',1)
    if int(prefix.split(' ',1)[0])!=pid:raise ValueError('Observed PID identity differs')
    fields=tail.split()
    if len(fields)<20 or fields[0] not in ('R','S','D','Z','T','t','X','x','K','W','P','I'):raise ValueError('Malformed Linux process state')
    return dict(pid=pid,state=fields[0],parent_pid=int(fields[1]),process_group=int(fields[2]),start_ticks=int(fields[19]))


def snapshot(pid):
    try:return parse_stat(pid,(Path('/proc')/str(pid)/'stat').read_bytes())
    except FileNotFoundError:return None


def dead(current,original):
    return current is None or current['start_ticks']!=original['start_ticks'] or current['state'] in ('Z','X','x')


def arm_probe(plan,prepared,args,record,artifacts,checkpoint):
    identity=protocol.require_prepared(prepared,plan)
    if identity.get('capability_scope')!='sampler_native':raise ValueError('Probe requires native-only scope')
    gpu_lock.assert_supervised_worker();gpu_lock.assert_retained_for_runtime()
    from sampler_session import Session,checked_private_root
    raw=Path(args.pipeline_pin).read_bytes()
    if protocol.sha(raw)!=identity['pipeline_pin_sha256']:raise ValueError('Probe source pin changed')
    pin=json.loads(raw);directory=checked_private_root(args.output)/'parent-death-probe'
    probe=Session('independent_process',plan['registration']['required_gpu_uuid'],directory,'parent-death-probe',artifacts,
        pipeline_pin=args.pipeline_pin,pipeline_pin_sha256=identity['pipeline_pin_sha256'],
        expected_source_sha256=pin['controller']['experiments/process-sampler-diagnostic/sampler_entry.py'],
        lock_fd=int(os.environ[gpu_lock.INHERITED_FD]),require_capability=lambda:protocol.require_prepared(prepared,plan),
        assert_supervised_worker=gpu_lock.assert_supervised_worker,assert_retained_lock=gpu_lock.assert_retained_for_runtime)
    try:
        ready=probe.start();child=probe.adapter.child.process.pid;observed=snapshot(child)
        if observed is None or dead(observed,observed) or observed['parent_pid']!=os.getpid() or observed['process_group']!=os.getpgrp():
            raise ValueError('Probe child is not live in its owned worker group')
        record.update(status='sampler_parent_death_probe_ready',gate_passed=False,
            native_parent_death_probe=dict(child_pid=child,worker_pid=os.getpid(),child_before=observed,ready=ready,
                directory=str(directory),ready_monotonic_seconds=time.perf_counter(),
                scope='Supervisor must kill only its actual worker and observe this armed child before group cleanup'))
        checkpoint();deadline=time.perf_counter()+30
        while time.perf_counter()<deadline:time.sleep(.05)
        raise TimeoutError('Public supervisor did not perform the planned owner-only kill')
    finally:probe.close()


def _cleanup_group(process):
    try:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass


def _retain_probe_files(output,record):
    from sampler_session import FILES,MAX_FILE_BYTES,checked_private_root
    directory=checked_private_root(output)/'parent-death-probe'
    artifacts=output.parent/(output.stem+'-artifacts');artifacts.mkdir(exist_ok=True);inventory={}
    for name in FILES:
        path=directory/name
        if not path.exists():continue
        if path.is_symlink() or not path.is_file():raise ValueError('Unsafe probe evidence')
        size=path.stat().st_size
        with path.open('rb') as stream:raw=stream.read(MAX_FILE_BYTES)
        target=artifacts/('parent-death-final-'+name)
        with target.open('xb') as stream:stream.write(raw)
        digest=hashlib.sha256(raw).hexdigest()
        record.setdefault('compiled_artifacts',{})[target.name]=dict(sha256=digest,path=str(target))
        inventory[name]=dict(artifact=target.name,sha256=digest,observed_file_bytes=size,retained_bytes=len(raw),truncated=size>len(raw))
    return inventory


def monitor_owned_worker(process,output,timeout,pin_sha256,atomic):
    if not isinstance(process,subprocess.Popen):raise ValueError('Actual owned Popen worker required')
    output=Path(output);deadline=time.perf_counter()+timeout
    try:
        while time.perf_counter()<deadline:
            if process.poll() is not None:
                stdout,stderr=process.communicate();_cleanup_group(process);return process.returncode,stdout,stderr
            record=json.loads(output.read_bytes()) if output.exists() else None
            if record and record.get('status')=='sampler_parent_death_probe_ready':break
            time.sleep(.05)
        else:raise TimeoutError('Native sampler worker exceeded public finite deadline')
        proof=record.get('public_proof',{});probe=record['native_parent_death_probe'];ready=probe['ready']
        if (record.get('mode')!='sampler-native' or proof.get('capability_scope')!='sampler_native'
            or proof.get('pipeline_pin_sha256')!=pin_sha256 or probe.get('worker_pid')!=process.pid
            or ready.get('parent_pid')!=process.pid or ready.get('worker_pid')!=probe.get('child_pid')
            or ready.get('pipeline_pin_sha256')!=pin_sha256
            or ready.get('parent_guard',{}).get('linux_parent_death_signal')!=int(signal.SIGKILL)):
            raise ValueError('Owned native probe identity differs')
        from sampler_session import checked_private_root
        expected=checked_private_root(output)/'parent-death-probe'
        if probe.get('directory')!=str(expected):raise ValueError('Probe escaped its private output tree')
        original=snapshot(probe['child_pid'])
        if (original is None or dead(original,original) or original['parent_pid']!=process.pid
            or original['process_group']!=process.pid or original['start_ticks']!=probe['child_before']['start_ticks']):
            raise ValueError('Probe child is not live in its owned group before kill')
        kill_clock=time.perf_counter();process.kill();stdout,stderr=process.communicate(timeout=10)
        owner_waited_clock=time.perf_counter();until=owner_waited_clock+3;after=snapshot(probe['child_pid'])
        while not dead(after,original) and time.perf_counter()<until:
            time.sleep(.05);after=snapshot(probe['child_pid'])
        observed_clock=time.perf_counter();qualified=process.returncode==-int(signal.SIGKILL) and dead(after,original)
        _cleanup_group(process)  # Only after the child-state observation.
        fixture=dict(qualified=qualified,worker_pid=process.pid,worker_returncode=process.returncode,
            child_pid=probe['child_pid'],child_before=original,child_after=after,
            owner_kill_monotonic_seconds=kill_clock,owner_waited_monotonic_seconds=owner_waited_clock,observation_monotonic_seconds=observed_clock,
            group_cleanup_before_observation=False,child_dead_observed=dead(after,original),
            child_waited_by_supervisor=False,probe_stream_expected_unclosed=True,
            scope='Owner-only SIGKILL then bounded Linux state observation; death/zombie/absence is observed, not grandchild wait/reaping or orderly shutdown. Normal method samples separately prove wait/close.')
        fixture['raw_files']=_retain_probe_files(output,record)
        if (not {'trace.jsonl','calls.jsonl','stderr.log','OWNERSHIP.json'}.issubset(fixture['raw_files'])
            or any(v['truncated'] for v in fixture['raw_files'].values())):qualified=False
        fixture['qualified']=qualified;record['native_parent_death_fixture']=fixture
        record.update(status='sampler_qualified' if qualified else 'sampler_rejection',gate_passed=qualified,
            native_sampler_qualified=qualified,gpu_work_started=False,native_supervisor_finished_utc=datetime.now(timezone.utc).isoformat())
        atomic(output,protocol.canonical(record)+b'\n');return 0 if qualified else 1,stdout,stderr
    except BaseException as exc:
        _cleanup_group(process);stdout,stderr=process.communicate(timeout=10)
        if hasattr(exc,'stdout'):exc.stdout,exc.stderr=stdout,stderr
        if output.exists():
            record=json.loads(output.read_bytes());record.update(status='sampler_rejection',gate_passed=False,
                native_sampler_qualified=False,native_supervisor_error=type(exc).__name__+': '+str(exc)[:512])
            atomic(output,protocol.canonical(record)+b'\n')
        raise
