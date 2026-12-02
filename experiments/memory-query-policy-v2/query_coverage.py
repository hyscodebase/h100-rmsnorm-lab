"""Unregistered CPU-only comparison of full and explicitly narrower coverage.

No runtime, dynamic library, process, SSH or GPU imports. These helpers alone
cannot confer native lifecycle or GPU eligibility.
"""
import math

COMMON = ('utilization_percent', 'power_watts', 'temperature_c')
MEMORY = ('memory_used_bytes', 'memory_total_bytes', 'memory_free_bytes')
COMMON_FUNCTIONS = ('nvmlDeviceGetUtilizationRates', 'nvmlDeviceGetPowerUsage', 'nvmlDeviceGetTemperature')
PROFILES = {'full_scalar':'sampled_each_query', 'omit_memory_info':'omitted_by_design'}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_profile(sample, profile):
    if profile not in PROFILES or sample.get('sample_profile') != profile:
        raise ValueError('Explicit matching sample profile required')
    if sample.get('memory_info_policy') != PROFILES[profile]:
        raise ValueError('Explicit memory information policy required')
    if profile == 'omit_memory_info':
        if any(name not in sample or sample[name] is not None for name in MEMORY):
            raise ValueError('Omitted memory values must be explicit null, never stale/zero filled')
        if ('nvmlDeviceGetMemoryInfo' in sample.get('function_statuses', {})
                or any(e.get('function') == 'nvmlDeviceGetMemoryInfo' for e in sample.get('function_envelopes', []))):
            raise ValueError('Omitted profile invoked memory information query')


def common_valid(sample):
    # A full-profile memory-only error remains explicit and may leave the common
    # three fields valid. It never becomes a full-field valid observation.
    return (sample.get('status') in ('valid', 'partial')
            and all(finite(sample.get(f)) and sample[f] >= 0 for f in COMMON)
            and sample['utilization_percent'] <= 100
            and all(sample.get('function_statuses', {}).get(f) == 0 for f in COMMON_FUNCTIONS))


def classify(samples, begin, end, profile, *, lifecycle_qualified=False):
    if not finite(begin) or not finite(end) or begin >= end or profile not in PROFILES:
        raise ValueError('Finite ordered bounds and registered profile required')
    points, outside = [], []
    for sample in samples:
        validate_profile(sample, profile)
        start = sample.get('monotonic_seconds')
        if not finite(start):raise ValueError('Finite sample start required')
        (points if begin <= start <= end else outside).append(sample)
    starts = [sample['monotonic_seconds'] for sample in points]
    if starts != sorted(starts):raise ValueError('Observed sample starts must remain ordered')
    gaps = [b-a for a,b in zip(starts,starts[1:])]
    edges = bool(starts and starts[0]-begin <= 1.5 and end-starts[-1] <= 1.5
                 and all(gap <= 1.5 for gap in gaps))
    common = bool(edges and all(common_valid(s) for s in points))
    # Exactly the earlier four required fields and status component are kept
    # separate. Omitting memory cannot satisfy this earlier full-field rule.
    full = bool(edges and all(s.get('status') == 'valid'
                and all(finite(s.get(f)) and s[f] >= 0 for f in (*COMMON, 'memory_used_bytes'))
                and s['utilization_percent'] <= 100 for s in points))
    missing_end = sum(not finite(s.get('query_end_monotonic_seconds')) for s in points)
    backwards_end = sum(finite(s.get('query_end_monotonic_seconds'))
                        and s['query_end_monotonic_seconds'] < s['monotonic_seconds'] for s in points)
    overruns = sum(finite(s.get('query_end_monotonic_seconds')) and s['query_end_monotonic_seconds'] > end for s in points)
    return dict(profile=profile, samples=points, out_of_window_samples=outside,
        common_required_fields=list(COMMON), memory_info_policy=PROFILES[profile],
        common_field_valid_count=sum(common_valid(s) for s in points),
        common_start_gap_coverage_complete=common, original_full_field_start_coverage_complete=full,
        lifecycle_qualified=lifecycle_qualified is True,
        common_operational_eligible=bool(common and lifecycle_qualified is True and not missing_end and not backwards_end and not overruns),
        original_full_field_operational_eligible=bool(full and lifecycle_qualified is True and not missing_end and not backwards_end and not overruns),
        internal_gaps_over_1_5_seconds=sum(gap > 1.5 for gap in gaps), query_end_missing_count=missing_end,
        query_end_before_start_count=backwards_end, query_end_overrun_count=overruns,
        scope='Common three-field diagnostic is a narrower information service. It does not satisfy or replace the earlier full-memory requirement; no interpolation or zero fill.')
