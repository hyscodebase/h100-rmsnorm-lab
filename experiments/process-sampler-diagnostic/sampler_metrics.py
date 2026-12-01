"""Offline classification of preserved frames; never loads NVML or CUDA."""
import hashlib
import math

import stream_contract as framing


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def classify(raw, receipt, begin, end, expected_ready):
    if not finite(begin) or not finite(end) or begin >= end:
        raise ValueError('Finite ordered measured boundaries required')
    required = {'method', 'source_sha256', 'pipeline_pin_sha256', 'worker_pid', 'parent_pid'}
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
    return dict(status='recorded' if samples else 'unavailable', interval_seconds=1, samples=samples,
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
