"""Offline classification of preserved frames; never loads NVML or CUDA."""
import hashlib
import math

import stream_contract as framing


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def classify(raw, receipt, begin, end, expected_ready):
    if not finite(begin) or not finite(end) or begin >= end:
        raise ValueError('Finite ordered measured boundaries required')
    required = {'method', 'source_sha256', 'pipeline_pin_sha256', 'worker_pid', 'parent_pid', 'sample_profile'}
    if set(expected_ready) != required:
        raise ValueError('Explicit complete sampler identity required')
    if expected_ready['method'] not in ('same_process_thread', 'independent_process'):
        raise ValueError('Unknown registered sampler method')
    parsed = framing.parse(raw, require_closed=False)
    reasons = []
    if receipt.get('trace_sha256') != hashlib.sha256(raw).hexdigest():
        reasons.append('retained_trace_hash_differs')
    if any(parsed['ready'].get(name) != value for name, value in expected_ready.items()):
        reasons.append('ready_identity_differs')
    ready_time = parsed['ready'].get('ready_monotonic_seconds')
    if (parsed['ready'].get('status') != 'initialized' or not finite(ready_time)
            or ready_time > begin):
        reasons.append('not_initialized_before_measured_begin')
    closed = parsed['closed'] or {}
    if (not parsed['stream_complete'] or receipt.get('stream_complete') is not True
            or closed.get('reason') != 'requested_stop'
            or not finite(closed.get('finished_monotonic_seconds'))
            or closed['finished_monotonic_seconds'] < end):
        reasons.append('reader_did_not_close_after_requested_stop')
    method = expected_ready['method']
    if method == 'independent_process':
        if (type(receipt.get('returncode')) is not int or receipt.get('returncode') != 0 or receipt.get('forced_kill') is not False
                or receipt.get('child_waited') is not True):
            reasons.append('owned_process_lifecycle_incomplete')
    elif receipt.get('thread_alive') is not False or receipt.get('error') is not None:
        reasons.append('owned_thread_lifecycle_incomplete')
    samples, outside = [], []
    for sample in parsed['samples']:
        (samples if begin <= sample['monotonic_seconds'] <= end else outside).append(sample)
    starts = [sample['monotonic_seconds'] for sample in samples]
    gaps = [right-left for left, right in zip(starts, starts[1:])]
    def valid_fields(sample):
        values = [sample.get(name) for name in ('utilization_percent', 'power_watts', 'memory_used_bytes', 'temperature_c')]
        return (sample['status'] == 'valid' and all(finite(value) and value >= 0 for value in values)
                and values[0] <= 100)
    first_gap = starts[0]-begin if starts else None
    last_gap = end-starts[-1] if starts else None
    legacy = bool(samples and all(valid_fields(sample) for sample in samples)
                  and first_gap <= 1.5 and last_gap <= 1.5 and all(gap <= 1.5 for gap in gaps))
    missing_ends = sum(not finite(sample.get('query_end_monotonic_seconds')) for sample in samples)
    overruns = [sample['query_end_monotonic_seconds']-end for sample in samples
                if finite(sample.get('query_end_monotonic_seconds')) and sample['query_end_monotonic_seconds'] > end]
    lifecycle = not reasons
    result = dict(status='recorded' if samples else 'unavailable', interval_seconds=1, samples=samples,
        out_of_window_samples=outside, sample_count=len(samples),
        valid_count=sum(sample['status'] == 'valid' for sample in samples),
        valid_required_fields_count=sum(valid_fields(sample) for sample in samples),
        legacy_start_coverage_complete=legacy, lifecycle_qualified=lifecycle,
        coverage_complete=bool(legacy and lifecycle),
        strict_operational_eligible=bool(legacy and lifecycle and not overruns and not missing_ends),
        first_start_delay_seconds=first_gap, last_start_to_end_seconds=last_gap,
        internal_gaps_over_1_5_seconds=sum(gap > 1.5 for gap in gaps),
        query_end_overrun_count=len(overruns), query_end_missing_count=missing_ends,
        maximum_query_end_overrun_seconds=max(overruns, default=0),
        lifecycle_rejection_reasons=reasons, method=method,
        period_start_monotonic_seconds=begin, period_end_monotonic_seconds=end,
        scope='Period-start point classification; lifecycle and no-query-end-overrun guards are separately declared. No time-weighted utilization, energy or isolated hardware/GIL/NVML/driver cause.')
    import coverage as query_coverage
    policy=query_coverage.classify(parsed['samples'],begin,end,expected_ready['sample_profile'],lifecycle_qualified=lifecycle)
    if policy['original_full_field_start_coverage_complete']!=legacy:
        raise ValueError('Original full-field classifier changed')
    result.update(policy)
    return result


def verify_observation(block,backend,record,plan,controller,pin_sha256,artifacts):
    """Independently rederive a positive unit's telemetry from transported bytes."""
    def require(ok,message):
        if not ok:raise ValueError(message)
    observed=block.get('telemetry',{});method=plan['sampler_diagnostic'][backend]
    worker,parent=record.get('worker_pid'),record.get('sampler_parent_parent_pid')
    require(type(worker) is int and worker>1 and record.get('sampler_parent_pid')==worker
        and type(parent) is int and parent>1,'Sampler worker ownership missing')
    receipt=observed.get('lifecycle_receipt',{});independent=method=='independent_process'
    child=receipt.get('pid') if independent else worker
    if independent:require(type(child) is int and child>1 and child!=worker and receipt.get('parent_pid')==worker,'Sampler child ownership missing')
    source='sampler_entry.py' if independent else 'thread_adapter.py'
    expected=dict(method=method,sample_profile=plan['sampler_diagnostic']['profiles'][backend],source_sha256=controller['experiments/memory-query-policy/'+source],
        pipeline_pin_sha256=pin_sha256,worker_pid=child,parent_pid=worker if independent else parent)
    require(observed.get('expected_ready_identity')==expected,'Recorded sampler expected identity differs')
    files=observed.get('raw_files',{});required={'trace.jsonl','calls.jsonl','OWNERSHIP.json','CHILD_RECEIPT.json','PROCESS_RECEIPT.json'} if independent else {'snapshot-trace.jsonl','snapshot-calls.jsonl','THREAD_RECEIPT.json'}
    require(required.issubset(files),'Required sampler raw files missing')
    names=set()
    for descriptor in files.values():
        name=descriptor.get('artifact');require(name in artifacts and name not in names,'Sampler artifact missing or duplicated');names.add(name)
        raw=artifacts[name]
        require(isinstance(raw,bytes) and len(raw)<=framing.MAX_BYTES and descriptor.get('truncated') is False
            and descriptor.get('retained_bytes')==len(raw)==descriptor.get('observed_file_bytes')
            and descriptor.get('sha256')==hashlib.sha256(raw).hexdigest(),'Sampler raw bytes/size/hash differ')
    def raw(name):return artifacts[files[name]['artifact']]
    if expected['sample_profile']=='omit_memory_info':
        for line in raw('calls.jsonl').splitlines():
            event=framing.strict_json(line)
            require(event.get('function')!='nvmlDeviceGetMemoryInfo','Omission profile raw log invoked memory query')
    trace=raw('trace.jsonl' if independent else 'snapshot-trace.jsonl');parsed=framing.parse(trace)
    derived=classify(trace,receipt,block['period_start_monotonic_seconds'],block['period_end_monotonic_seconds'],expected)
    require(derived['lifecycle_qualified'] is True,'Transported sampler lifecycle incomplete')
    require(all(observed.get(key)==value for key,value in derived.items()),'Recorded telemetry differs from retained raw classification')
    saved=framing.strict_json(raw('PROCESS_RECEIPT.json' if independent else 'THREAD_RECEIPT.json'))
    require(saved==receipt,'Retained sampler receipt differs')
    if independent:
        child_receipt=framing.strict_json(raw('CHILD_RECEIPT.json'))
        require(child_receipt=={key:value for key,value in receipt.items() if key!='method'},'Owned child receipt differs')
        ready=parsed['ready'];guard=ready.get('parent_guard',{});owner=framing.strict_json(raw('OWNERSHIP.json'))
        require(guard.get('pid')==child and guard.get('parent_pid')==worker and guard.get('linux_parent_death_signal')==9
            and type(guard.get('host_lock_fd')) is int and owner.get('pass_fds')==[guard['host_lock_fd']]
            and owner.get('pid')==child and owner.get('parent_pid')==worker and owner.get('source_sha256')==expected['source_sha256'],
            'Transported sampler guard/ownership differs')
    return dict(classification=derived,closed=parsed['closed'],ready=parsed['ready'])
