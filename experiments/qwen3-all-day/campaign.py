"""Run the frozen schedule sequentially, with durable receipts and a hard deadline."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import tarfile
import time

from schedule import continuation_schedule, schedule

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, result):
    partial = path.with_suffix('.tmp')
    with partial.open('w') as handle:
        json.dump(result, handle, sort_keys=True, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=8)


@contextmanager
def sensor(path, errors, gpu_uuid=None):
    device = ['-i', gpu_uuid] if gpu_uuid else []
    command = ['nvidia-smi', *device, '--query-gpu=timestamp,name,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.sm,clocks.mem', '--format=csv', '-l', '2']
    with path.open('w') as log, errors.open('w') as err:
        process = subprocess.Popen(command, stdout=log, stderr=err, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
        try:
            yield
        finally:
            stop_process(process)


def read_status(root):
    return [json.loads(p.read_text()) for p in sorted((root / 'units').glob('*/receipt.json'))]


def rollup(root):
    rows = read_status(root)
    counts = Counter(x['status'] for x in rows)
    by_case = defaultdict(list)
    elapsed = tokens = 0
    for row in rows:
        if row['status'] != 'measured':
            continue
        by_case[row['case']].append(row)
        elapsed += row['seconds']
        tokens += row['generated_tokens']
    out = {'updated_utc': now(), 'counts': dict(counts), 'measured_wall_s': elapsed,
           'generated_tokens': tokens, 'cases': {}}
    for key, items in by_case.items():
        gains = [x['gain_pct'] for x in items if x['gain_pct'] is not None]
        out['cases'][key] = {'n': len(items), 'gains_pct': gains,
                             'median_pct': statistics.median(gains) if gains else None}
    write(root / 'summary.json', out)
    return out


def read_closed_arm(result, exit_path, identity):
    if not result.is_file() or not exit_path.is_file():
        raise RuntimeError('previous attempt has no closed result and successful exit receipt')
    process_exit = json.loads(exit_path.read_text())
    record = json.loads(result.read_text())
    if process_exit.get('returncode') != 0:
        raise RuntimeError('previous worker did not exit successfully')
    if process_exit.get('result_sha256') not in (None, sha(result)):
        raise RuntimeError('previous worker result differs from its exit receipt')
    if any(record.get(key) != value for key, value in identity.items()):
        raise RuntimeError('previous worker result belongs to a different registered arm')
    return record


def run_arm(args, spec, seed, arm, index, dest, schedule_hash):
    stem = dest / f'{index:02d}-{arm}'
    result, log_path = stem.with_suffix('.json'), stem.with_suffix('.log')
    exit_path = dest / f'{index:02d}-exit.json'
    identity = {'spec': spec, 'seed': seed, 'arm': arm, 'schedule_hash': schedule_hash, 'source_id': args.source}
    if result.exists():
        return read_closed_arm(result, exit_path, identity)
    if log_path.exists() or exit_path.exists():
        raise RuntimeError('previous attempt has no closed result')
    runtime = args.modern if spec['lane'] == 'modern' else args.runtime
    within = min(args.cutoff - 12, time.time() + 9 * 60)
    hard_limit = max(1, int(within - time.time()))
    cmd = ['timeout', '-k', '8s', f'{hard_limit}s', str(runtime), str(HERE / 'worker.py'),
           '--spec', json.dumps(spec, sort_keys=True),
           '--model', str(args.model), '--dataset', str(args.dataset), '--result', str(result),
           '--seed', str(seed), '--arm', arm, '--cutoff', str(args.cutoff), '--stop', str(args.stop),
           '--schedule-hash', schedule_hash, '--source-id', args.source]
    write(dest / f'{index:02d}-start.json', {'time_utc': now(), 'arm': arm, 'case': spec['name'], 'seed': seed})
    process = None
    env = os.environ.copy()
    if args.expected_gpu:
        env['CUDA_VISIBLE_DEVICES'] = args.expected_gpu
    with log_path.open('w') as log, sensor(stem.with_suffix('.csv'), stem.with_suffix('.sensor.stderr'),
                                           args.expected_gpu):
        try:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       start_new_session=True, env=env)
            while process.poll() is None:
                if args.stop.exists() or time.time() >= within:
                    stop_process(process)
                    break
                time.sleep(2)
        finally:
            stop_process(process)
    write(exit_path, {'time_utc': now(), 'returncode': process.returncode,
                      'result_sha256': sha(result) if result.is_file() else None})
    if process.returncode or not result.exists():
        raise RuntimeError('worker failed or hit a stop boundary; see retained log')
    return read_closed_arm(result, exit_path, identity)


def one(args, row, dest, schedule_hash):
    spec, seed = row['spec'], row['seed']
    if spec['lane'] == 'graph':
        arms = ('stock', 'candidate', 'candidate', 'stock')
        if seed % 2 == 0:
            arms = ('candidate', 'stock', 'stock', 'candidate')
    else:
        arms = ('paired',) if spec['lane'] == 'eager' else ('solo',)
    records = []
    for index, arm in enumerate(arms):
        if args.stop.exists() or args.cutoff - time.time() < 30:
            raise InterruptedError('no new arm before cutover')
        write(args.root / 'status.json', {'state': 'running', 'case': spec['name'], 'seed': seed,
                                          'arm': arm, 'arm_number': index + 1, 'arms': len(arms),
                                          'cutoff_utc': args.cutoff_text, 'utc': now()})
        records.append(run_arm(args, spec, seed, arm, index, dest, schedule_hash))
        if records[-1]['status'] != 'measured':
            return {'status': records[-1]['status']}
    if len({x['output_hash'] for x in records}) != 1 or len({x['input_hash'] for x in records}) != 1:
        return {'status': 'cross_process_output_rejection'}
    rates = defaultdict(list)
    seconds = tokens = 0
    latencies = defaultdict(list)
    for record in records:
        for period in record['periods']:
            name = period['arm']
            rates[name].append(period['output_tokens_per_s'])
            for run in period['runs']:
                seconds += run['wall_s']
                tokens += sum(run['output_lengths'])
                if 'ttft' in run['latencies']:
                    latencies[name].append(run['latencies'])
    medians = {name: statistics.median(metrics) for name, metrics in rates.items()}
    gain = 100 * (medians['candidate'] / medians['stock'] - 1) if 'candidate' in medians else None
    return {'status': 'measured', 'gain_pct': gain, 'rates': rates, 'medians': medians,
            'seconds': seconds, 'generated_tokens': tokens, 'arm_latency_runs': {k: len(v) for k,v in latencies.items()},
            'result_hashes': {f'{i:02d}-{r["arm"]}.json': sha(dest / f'{i:02d}-{r["arm"]}.json')
                              for i,r in enumerate(records)}}


def archive(root):
    tmp = root / 'final-evidence.tar.gz.partial'
    with tarfile.open(tmp, 'w:gz', compresslevel=3) as tar:
        for name in ('status.json', 'summary.json', 'registration.json', 'handoff.json', 'units'):
            if (root / name).exists():
                tar.add(root / name, arcname=name)
    tmp.replace(root / 'final-evidence.tar.gz')


def assigned_gpu_is_idle(gpu_uuid):
    gpu = subprocess.run(['nvidia-smi', '-i', gpu_uuid, '--query-gpu=name,uuid',
                          '--format=csv,noheader'], capture_output=True, text=True, timeout=8, check=True)
    name, actual_uuid = map(str.strip, gpu.stdout.strip().split(','))
    if 'H100' not in name or actual_uuid != gpu_uuid:
        raise RuntimeError('original H100 assignment is unavailable')
    jobs = subprocess.run(['nvidia-smi', '-i', gpu_uuid, '--query-compute-apps=pid',
                           '--format=csv,noheader'], capture_output=True, text=True, timeout=8, check=True)
    return not jobs.stdout.strip()


def wait_for_handoff(args):
    predecessor = args.after
    registered = predecessor / 'registration.json'
    prior_registration = json.loads(registered.read_text())
    if prior_registration['work'] != schedule():
        raise RuntimeError('original schedule changed')
    for name in ('worker.py', 'schedule.py'):
        if not (HERE / name).is_file():
            raise RuntimeError(f'continuation source missing: {name}')
    if sha(HERE / 'worker.py') != prior_registration['files']['worker.py']:
        raise RuntimeError('worker bytes differ from the original run')
    device_binding = hashlib.sha256(args.expected_gpu.encode()).hexdigest()
    registered_device = prior_registration.get('device_binding_sha256')
    if registered_device is not None and registered_device != device_binding:
        raise RuntimeError('the original registration names a different H100')
    write(args.root / 'status.json', {'state': 'armed', 'utc': now(),
                                      'predecessor_cutoff_utc': prior_registration['cutoff_utc'],
                                      'cutoff_utc': args.cutoff_text})
    prior_lock = (predecessor / 'coordinator.lock').open('r+')
    while time.time() < args.cutoff - 45:
        if args.stop.exists() or (predecessor / 'paused').exists():
            return 'predecessor_or_continuation_paused', None
        status = json.loads((predecessor / 'status.json').read_text())
        if status['state'] == 'paused':
            return 'predecessor_paused', None
        try:
            fcntl.flock(prior_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(12)
            continue
        status = json.loads((predecessor / 'status.json').read_text())
        if status['state'] not in ('schedule_exhausted', 'deadline'):
            return 'predecessor_not_closed', None
        try:
            idle = assigned_gpu_is_idle(args.expected_gpu)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return 'original_gpu_unavailable', None
        if not idle:
            fcntl.flock(prior_lock, fcntl.LOCK_UN)
            time.sleep(12)
            continue
        write(args.root / 'handoff.json', {'utc': now(), 'predecessor_state': status['state'],
                                           'predecessor_registration_sha256': sha(registered),
                                           'device_binding_sha256': device_binding,
                                           'predecessor_device_verified': registered_device is not None})
        return 'ready', prior_lock
    return 'deadline_before_handoff', None


def main():
    cli = argparse.ArgumentParser()
    for name in ('root', 'runtime', 'model', 'dataset', 'modern', 'modern_ready'):
        cli.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    cli.add_argument('--cutoff', type=float, required=True)
    cli.add_argument('--source', required=True)
    cli.add_argument('--after', type=Path)
    cli.add_argument('--expected-gpu')
    args = cli.parse_args()
    if args.after and not args.expected_gpu:
        cli.error('--after requires --expected-gpu')
    if args.after and args.after.resolve() == args.root.resolve():
        cli.error('the same directory cannot be its own predecessor')
    args.cutoff_text = datetime.fromtimestamp(args.cutoff, timezone.utc).isoformat()
    args.root.mkdir(exist_ok=True, parents=True)
    (args.root / 'units').mkdir(exist_ok=True)
    args.stop = args.root / 'paused'
    lock = (args.root / 'coordinator.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = schedule()
    if args.after:
        rows += continuation_schedule()
    registration = {'source': args.source, 'cutoff_utc': args.cutoff_text, 'work': rows,
                    'files': {path.name: sha(path) for path in sorted(HERE.glob('*.py'))}}
    if args.after:
        registration['continuation'] = {'registration_sha256': sha(args.after / 'registration.json'),
                                         'device_binding_sha256': hashlib.sha256(args.expected_gpu.encode()).hexdigest()}
    elif args.expected_gpu:
        registration['device_binding_sha256'] = hashlib.sha256(args.expected_gpu.encode()).hexdigest()
    registered = args.root / 'registration.json'
    if registered.exists():
        if json.loads(registered.read_text()) != registration:
            raise RuntimeError('frozen campaign differs from registration')
    else:
        write(registered, registration)
    registration_hash = sha(registered)
    started = time.monotonic()
    state = 'schedule_exhausted'
    try:
        prior = []
        if args.after:
            state, prior_lock = wait_for_handoff(args)
            if state != 'ready':
                return
            prior = read_status(args.after)
        elif args.expected_gpu and not assigned_gpu_is_idle(args.expected_gpu):
            state = 'bound_gpu_busy'
            return
        state = 'schedule_exhausted'
        previously_closed = {(row['case'], row['seed']) for row in prior
                             if row['status'] != 'partial_at_boundary'}
        disabled = {row['case'] for row in prior + read_status(args.root) if row['status'] in
                    ('worker_failure', 'numerical_rejection', 'cross_process_output_rejection', 'timing_rejection')}
        for row in rows:
            if args.stop.exists() or time.time() >= args.cutoff - 45:
                state = 'paused' if args.stop.exists() else 'deadline'
                break
            spec, seed = row['spec'], row['seed']
            if spec['name'] in disabled or (spec['name'], seed) in previously_closed:
                continue
            dest = args.root / 'units' / f'{spec["name"]}-s{seed}'
            if (dest / 'receipt.json').exists():
                continue
            if (spec['lane'] == 'modern' and not args.modern_ready.exists()
                    or spec['workload'] == 'dolly' and not args.dataset.exists()):
                continue
            dest.mkdir(exist_ok=True)
            try:
                result = one(args, row, dest, registration_hash)
            except (OSError, RuntimeError, InterruptedError) as exc:
                if args.stop.exists() or time.time() >= args.cutoff - 45:
                    state = 'paused' if args.stop.exists() else 'deadline'
                    result = {'status': 'partial_at_boundary', 'reason': str(exc)}
                else:
                    result = {'status': 'worker_failure', 'reason': str(exc)}
            write(dest / 'receipt.json', {'case': spec['name'], 'lane': spec['lane'], 'seed': seed,
                                          'utc': now(), 'source': args.source, **result})
            if result['status'] not in ('measured', 'no_eligible_calls'):
                disabled.add(spec['name'])
            rollup(args.root)
            print(spec['name'], seed, result['status'], result.get('gain_pct'), flush=True)
            if result['status'] == 'partial_at_boundary':
                break
    finally:
        summary = rollup(args.root)
        write(args.root / 'status.json', {'state': state, 'utc': now(), 'cutoff_utc': args.cutoff_text,
                                          'elapsed_this_process_s': time.monotonic() - started,
                                          'counts': summary['counts']})
        archive(args.root)


if __name__ == '__main__':
    main()
