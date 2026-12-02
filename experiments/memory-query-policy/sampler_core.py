"""Common prospective sampling loop; no NVML/process/CUDA imports or CLI.

The future thread/process adapters supply the same guarded reader and bounded
record writer. Runtime registration/native qualification are still absent.
"""
import time
import resource
import sys


def run_loop(reader,append,poll_stop,ready_metadata,*,interval_seconds=1,maximum_seconds=180,maximum_samples=512):
    if interval_seconds!=1 or type(maximum_samples) is not int or not 1<=maximum_samples<=512:
        raise ValueError('Frozen one-second bounded sampling cadence required')
    if not 0<maximum_seconds<=180:raise ValueError('Finite sampler deadline required')
    if reader.reason is not None or reader.initialized is not True:
        reader.close();raise ValueError('Reader not initialized; no ready acknowledgement')
    begin=time.perf_counter();thread_begin=time.thread_time_ns();process_begin=time.process_time_ns();scheduled=begin;count=0;reason=None;payload=None
    ready=dict(ready_metadata,kind='ready',schema_version=1,status='initialized',
        ready_monotonic_seconds=begin,initialization_trace=list(reader.trace),
        nvml_library_mapping=getattr(reader,'library_mapping',dict(status='unavailable',reason='Reader did not provide mapping metadata')))
    try:
        append(ready)
        while count<maximum_samples:
            if time.perf_counter()-begin>=maximum_seconds:reason='deadline';break
            payload=poll_stop(max(0.,scheduled-time.perf_counter()))
            if payload is not None:
                reason='input_closed' if isinstance(payload,dict) and payload.get('input_closed') is True else 'requested_stop'
                break
            if time.perf_counter()-begin>=maximum_seconds:reason='deadline';break
            left=time.perf_counter()
            try:sample=reader.read(scheduled)
            except Exception as exc:
                sample=dict(status='error',monotonic_seconds=left,unix_time_seconds=time.time(),
                    scheduled_monotonic_seconds=scheduled,query_end_monotonic_seconds=time.perf_counter(),
                    error=type(exc).__name__+': '+str(exc)[:512],function_envelopes=list(reader.trace))
                profile=getattr(reader,'profile','full_scalar')
                sample.update(sample_profile=profile,
                    memory_info_policy='sampled_each_query' if profile=='full_scalar' else 'omitted_by_design',
                    memory_used_bytes=None,memory_total_bytes=None,memory_free_bytes=None)
            append(dict(kind='sample',index=count,sample=sample));count+=1;scheduled+=1.
        if reason is None:reason='sample_cap'
    finally:
        # A hanging/failed shutdown cannot produce a misleading closed frame.
        reader.close()
    usage=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
    closed=dict(kind='closed',sample_count=count,reason=reason,stop_payload=payload,
        finished_monotonic_seconds=time.perf_counter(),sampler_loop_thread_cpu_ns=time.thread_time_ns()-thread_begin,
        sampler_loop_process_cpu_ns=time.process_time_ns()-process_begin,
        process_usage_at_close=dict(user_seconds=usage.ru_utime,system_seconds=usage.ru_stime,maxrss=usage.ru_maxrss,
            waited_children_user_seconds=children.ru_utime,waited_children_system_seconds=children.ru_stime,platform=sys.platform),
        cpu_scope='Loop counters exclude reader initialization; process counters include all parent threads in the thread arm. Usage-at-close covers the whole owning process and its waited children; no total sampler/energy comparison is inferred.',
        scope='Framing/lifecycle completion is not coverage eligibility')
    append(closed);return closed
