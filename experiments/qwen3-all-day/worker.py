"""One workload, one input seed and one bounded, checkpointed comparison."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
for folder in ('qwen3-model-transfer', 'rmsnorm-residual/vllm', 'current-vllm-qualification'):
    sys.path.insert(0, str(HERE.parent / folder))

from model_transfer import NormDispatcher, REVISION, atomic_record, deadline, digest

DOLLY_SHA256 = '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'


def utc():
    return datetime.now(timezone.utc).isoformat()


class ScopedDispatch(NormDispatcher):
    def __init__(self, torch, original, candidate, batch, target):
        super().__init__(torch, original, candidate)
        self.batch = batch
        self.target = target
        self.capture_rows = Counter()
        self.audit_capture = False

    def eligible(self, x, residual, weight, eps):
        if not super().eligible(x, residual, weight, eps):
            return False
        if self.target == 'decode':
            return x.shape[0] == self.batch
        if self.target == 'prefill':
            return x.shape[0] != self.batch
        return True

    def __call__(self, x, residual, weight, epsilon):
        if self.audit_capture and self.eligible(x, residual, weight, epsilon):
            if self.torch.cuda.is_current_stream_capturing():
                self.capture_rows[x.shape[0]] += 1
        return super().__call__(x, residual, weight, epsilon)


def input_tokens(spec, seed, model, dataset):
    rnd = random.Random(seed)
    n, length = spec['requests'], spec['prompt']
    if spec['workload'] == 'token':
        ids = [[rnd.randrange(100, 50_000) for _ in range(length)] for _ in range(n)]
    elif spec['workload'] == 'dolly':
        raw = Path(dataset).read_bytes()
        if hashlib.sha256(raw).hexdigest() != DOLLY_SHA256:
            raise ValueError('Dolly file differs from the registered dataset')
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        rows = raw.decode('utf-8').splitlines()
        ids = []
        for index in rnd.sample(range(len(rows)), n):
            row = json.loads(rows[index])
            message = row['instruction'] + ('\n' + row['context'] if row.get('context') else '')
            tokens = tokenizer.encode(message, add_special_tokens=False)
            ids.append(tokens[:length] or [100])
    else:
        raise ValueError(f"unsupported workload {spec['workload']}")
    return [{'prompt_token_ids': x} for x in ids]


def quantile(xs, p):
    if not xs:
        return None
    data = sorted(xs)
    return data[min(len(data) - 1, int(len(data) * p))]


def generation(torch, engine, sample, dispatcher, inputs, arm, cutoff, stop):
    deadline(cutoff)
    if stop.exists():
        raise InterruptedError('pause marker')
    dispatcher.mode = arm
    dispatcher.reset()
    torch.cuda.synchronize()
    started = utc()
    begin = time.perf_counter()
    results = engine.generate(inputs, sample, use_tqdm=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    output = [list(x.outputs[0].token_ids) for x in results]
    lengths = [len(x) for x in output]
    latencies = []
    for request in results:
        m = getattr(request, 'metrics', None)
        if m is None or not getattr(m, 'first_token_time', None) or not getattr(m, 'finished_time', None):
            continue
        latencies.append([m.first_token_time - m.arrival_time, m.finished_time - m.arrival_time,
                          (m.finished_time - m.first_token_time) / max(1, len(request.outputs[0].token_ids) - 1)])
    return {'arm': arm, 'started_utc': started, 'finished_utc': utc(), 'wall_s': seconds,
            'output_hash': digest(output), 'output_lengths': lengths,
            'latency_samples': len(latencies),
            'latencies': {name: [quantile(column, p) for p in (0.50, 0.95, 0.99)]
                          for name, column in zip(('ttft', 'request', 'tpot'), zip(*latencies))},
            **dispatcher.telemetry()}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--spec', required=True)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--arm', required=True, choices=('paired', 'stock', 'candidate', 'solo'))
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--dataset', type=Path, required=True)
    cli.add_argument('--result', type=Path, required=True)
    cli.add_argument('--cutoff', type=float, required=True)
    cli.add_argument('--stop', type=Path, required=True)
    cli.add_argument('--schedule-hash', required=True)
    cli.add_argument('--source-id', required=True)
    args = cli.parse_args()
    spec = json.loads(args.spec)
    deadline(args.cutoff)
    if args.result.exists() or args.stop.exists():
        raise RuntimeError('checkpoint exists or campaign paused')
    if (args.model.parent / 'download.complete').read_text().strip() != REVISION:
        raise RuntimeError('unexpected checkpoint revision')
    os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'VLLM_NO_USAGE_STATS': '1', 'TOKENIZERS_PARALLELISM': 'false'})
    if spec['lane'] != 'modern':
        os.environ['VLLM_USE_V1'] = '0'
    from gpu_lock import acquire
    lock = acquire()
    lock.retain_until_process_exit()
    import torch
    import vllm
    from vllm import LLM, SamplingParams, _custom_ops
    from shuffle_kernel import fused_shuffle
    if 'H100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('unexpected GPU')
    expected = '0.32.0' if spec['lane'] == 'modern' else '0.10.0'
    if vllm.__version__.split('+')[0] != expected:
        raise RuntimeError(f'unexpected vLLM version {vllm.__version__}')

    n, length, out = (spec[k] for k in ('requests', 'prompt', 'output'))
    inputs = input_tokens(spec, args.seed, args.model, args.dataset)
    warm = input_tokens(spec, args.seed + 10_000_000, args.model, args.dataset)
    opts = {'dtype': 'bfloat16', 'max_model_len': max(1024, length + out + 128),
            'max_num_batched_tokens': max(4096, n * length), 'max_num_seqs': max(32, n),
            'gpu_memory_utilization': 0.78, 'enable_prefix_caching': False, 'disable_log_stats': True,
            'enforce_eager': spec['lane'] == 'eager'}
    if spec['lane'] != 'modern':
        opts['enable_chunked_prefill'] = False
    if spec['lane'] == 'graph':
        opts['compilation_config'] = {'cudagraph_capture_sizes': [1, n]}
    sample = SamplingParams(temperature=0.0, max_tokens=out, ignore_eos=True, detokenize=False)
    dispatcher = ScopedDispatch(torch, getattr(_custom_ops, 'fused_add_rms_norm', None), fused_shuffle,
                                n, spec['target'])
    # For modern stock the installed implementation, IR and scheduler remain unmodified.
    if spec['lane'] != 'modern':
        _custom_ops.fused_add_rms_norm = dispatcher
    if args.arm == 'candidate':
        dispatcher.mode = 'candidate'
        if spec['lane'] == 'graph' and spec['target'] == 'decode':
            dispatcher.audit_capture = True
            x = torch.zeros((n, 4096), dtype=torch.bfloat16, device='cuda')
            residual = torch.zeros_like(x)
            weight = torch.ones((4096,), dtype=torch.bfloat16, device='cuda')
            fused_shuffle(x, residual, weight)
            torch.cuda.synchronize()
            del x, residual, weight
    started = utc()
    engine = LLM(model=str(args.model), **opts)
    dispatcher.audit_capture = False
    captured = dict(dispatcher.capture_rows)
    record = {'schema': 1, 'model_revision': REVISION, 'spec': spec, 'input_hash': digest(inputs),
              'prompt_lengths': [len(x['prompt_token_ids']) for x in inputs], 'seed': args.seed,
              'arm': args.arm, 'started_utc': started, 'capture_candidate_rows': captured,
              'options': opts, 'vllm': vllm.__version__, 'torch': torch.__version__,
              'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'periods': [],
              'schedule_hash': args.schedule_hash, 'source_id': args.source_id,
              'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def run(source, arm):
        return generation(torch, engine, sample, dispatcher, source, arm, args.cutoff, args.stop)

    if args.arm == 'paired':
        shadow = run(inputs, 'shadow')
        record['shadow'] = shadow
        if not shadow['checked_calls'] or any(shadow['bit_mismatches'].values()):
            record['status'] = 'no_eligible_calls' if not shadow['checked_calls'] else 'numerical_rejection'
            record['finished_utc'] = utc()
            atomic_record(args.result, record)
            return
        order = ('stock', 'candidate', 'candidate', 'stock')
        if args.seed % 2 == 0:
            order = ('candidate', 'stock', 'stock', 'candidate')
        target = shadow['output_hash']
        for a in ('stock', 'candidate'):
            run(warm, a)
    else:
        order = (args.arm,)
        run(warm, args.arm)
        target = None
    accepted = True
    for index, arm in enumerate(order):
        runs = []
        for _ in range(spec['repeats']):
            entry = run(inputs, arm)
            target = target or entry['output_hash']
            accepted &= entry['output_hash'] == target and entry['output_lengths'] == [out] * n
            if args.arm == 'paired' and arm == 'candidate':
                accepted &= entry['candidate_calls'] == record['shadow']['checked_calls']
            runs.append(entry)
        rates = n * out * len(runs) / sum(r['wall_s'] for r in runs)
        record['periods'].append({'index': index, 'arm': arm, 'runs': runs, 'output_tokens_per_s': rates})
        record['status'] = 'partial'
        atomic_record(args.result.with_suffix('.progress.json'), record)
    if args.arm == 'candidate' and spec['lane'] == 'graph' and spec['target'] == 'decode':
        accepted &= captured.get(n, 0) > 0
    if args.arm == 'candidate' and spec['target'] == 'prefill':
        accepted &= any(row['candidate_calls'] > 0 for period in record['periods'] for row in period['runs'])
    record.update({'status': 'measured' if accepted else 'timing_rejection', 'output_hash': target,
                   'finished_utc': utc()})
    atomic_record(args.result, record)


if __name__ == '__main__':
    main()
