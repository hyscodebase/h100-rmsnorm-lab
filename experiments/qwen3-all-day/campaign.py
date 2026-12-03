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

from schedule import schedule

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
def sensor(path, errors):
    command = ['nvidia-smi', '--query-gpu=timestamp,name,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.sm,clocks.mem', '--format=csv', '-l', '2']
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


def run_arm(args, spec, seed, arm, index, dest, schedule_hash):
    stem = dest / f'{index:02d}-{arm}'
    result, log_path = stem.with_suffix('.json'), stem.with_suffix('.log')
    if result.exists():
        return json.loads(result.read_text())
    if log_path.exists():
        raise RuntimeError('previous attempt has no closed result')
    runtime = args.modern if spec['lane'] == 'modern' else args.runtime
    within = min(args.cutoff, time.time() + 9 * 60)
    hard_limit = max(1, int(within - time.time()))
    cmd = ['timeout', '-k', '8s', f'{hard_limit}s', str(runtime), str(HERE / 'worker.py'),
           '--spec', json.dumps(spec, sort_keys=True),
           '--model', str(args.model), '--dataset', str(args.dataset), '--result', str(result),
           '--seed', str(seed), '--arm', arm, '--cutoff', str(args.cutoff), '--stop', str(args.stop),
           '--schedule-hash', schedule_hash, '--source-id', args.source]
    write(dest / f'{index:02d}-start.json', {'time_utc': now(), 'arm': arm, 'case': spec['name'], 'seed': seed})
    process = None
    with log_path.open('w') as log, sensor(stem.with_suffix('.csv'), stem.with_suffix('.sensor.stderr')):
        try:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       start_new_session=True)
            while process.poll() is None:
                if args.stop.exists() or time.time() >= within:
                    stop_process(process)
                    break
                time.sleep(2)
        finally:
            stop_process(process)
    write(dest / f'{index:02d}-exit.json', {'time_utc': now(), 'returncode': process.returncode})
    if process.returncode or not result.exists():
        raise RuntimeError('worker failed or hit a stop boundary; see retained log')
    return json.loads(result.read_text())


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
        for name in ('status.json', 'summary.json', 'registration.json', 'units'):
            tar.add(root / name, arcname=name)
    tmp.replace(root / 'final-evidence.tar.gz')


def main():
    cli = argparse.ArgumentParser()
    for name in ('root', 'runtime', 'model', 'dataset', 'modern', 'modern_ready'):
        cli.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    cli.add_argument('--cutoff', type=float, required=True)
    cli.add_argument('--source', required=True)
    args = cli.parse_args()
    args.cutoff_text = datetime.fromtimestamp(args.cutoff, timezone.utc).isoformat()
    args.root.mkdir(exist_ok=True, parents=True)
    (args.root / 'units').mkdir(exist_ok=True)
    args.stop = args.root / 'paused'
    lock = (args.root / 'coordinator.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = schedule()
    registration = {'source': args.source, 'cutoff_utc': args.cutoff_text, 'work': rows,
                    'files': {path.name: sha(path) for path in sorted(HERE.glob('*.py'))}}
    registered = args.root / 'registration.json'
    if registered.exists():
        if json.loads(registered.read_text()) != registration:
            raise RuntimeError('frozen campaign differs from registration')
    else:
        write(registered, registration)
    registration_hash = sha(registered)
    disabled = {row['case'] for row in read_status(args.root) if row['status'] in
                ('worker_failure', 'numerical_rejection', 'cross_process_output_rejection', 'timing_rejection')}
    started = time.monotonic()
    state = 'schedule_exhausted'
    try:
        for row in rows:
            if args.stop.exists() or time.time() >= args.cutoff - 45:
                state = 'paused' if args.stop.exists() else 'deadline'
                break
            spec, seed = row['spec'], row['seed']
            if spec['name'] in disabled:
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
