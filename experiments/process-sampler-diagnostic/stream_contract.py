"""Bounded CPU JSONL framing only. No NVML, subprocess, CUDA or GPU admission."""
import json
import math

MAX_LINE=8192
MAX_BYTES=8*(1<<20)
MAX_SAMPLES=512


def require_registered(plan):
    if plan.get('registered') is not True:raise ValueError('registered=false; no sampler/GPU runtime')
    raise ValueError('Draft has no implemented sealed runtime capability')


def strict_json(raw):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('Duplicate frame key')
            d[k]=v
        return d
    def reject(value):raise ValueError('Nonfinite frame number: '+value)
    d=json.loads(raw,object_pairs_hook=pairs,parse_constant=reject)
    def check(v):
        if isinstance(v,float) and not math.isfinite(v):raise ValueError('Nonfinite frame exponent')
        if isinstance(v,dict):
            for x in v.values():check(x)
        if isinstance(v,list):
            for x in v:check(x)
    check(d)
    if not isinstance(d,dict):raise ValueError('Frame must be a JSON object')
    return d


def encode(frame):
    raw=json.dumps(frame,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    if len(raw)>MAX_LINE:raise ValueError('Oversized frame')
    return raw


def parse(raw,*,require_closed=True):
    if not isinstance(raw,bytes) or len(raw)>MAX_BYTES:raise ValueError('Stream byte bound exceeded')
    lines=raw.splitlines(keepends=True)
    if len(lines)>MAX_SAMPLES+2:raise ValueError('Stream frame bound exceeded')
    trailing=b''
    if lines and not lines[-1].endswith(b'\n'):
        trailing=lines.pop()
        if require_closed:raise ValueError('Truncated final frame')
    frames=[]
    for line in lines:
        if len(line)>MAX_LINE:raise ValueError('Oversized frame')
        frames.append(strict_json(line))
    if not frames or frames[0].get('kind')!='ready' or type(frames[0].get('schema_version')) is not int or frames[0]['schema_version']!=1:
        raise ValueError('Missing versioned ready frame')
    ready=frames[0]
    for field in ('worker_pid','parent_pid'):
        if type(ready.get(field)) is not int or ready[field]<=0:raise ValueError('Invalid sampler lifecycle PID')
    samples=[];closed=None;previous=None
    for frame in frames[1:]:
        if closed is not None:raise ValueError('Frame after close')
        if frame.get('kind')=='sample':
            if type(frame.get('index')) is not int or frame['index']!=len(samples):raise ValueError('Sample sequence differs')
            sample=frame.get('sample',{})
            if sample.get('status') not in ('valid','partial','error'):raise ValueError('Missing observation status')
            begin,end=sample.get('monotonic_seconds'),sample.get('query_end_monotonic_seconds')
            if (type(begin) not in (int,float) or type(end) not in (int,float)
                    or not math.isfinite(begin) or not math.isfinite(end) or end<begin
                    or previous is not None and begin<previous):raise ValueError('Invalid ordered query clocks')
            previous=begin;samples.append(sample)
            if len(samples)>MAX_SAMPLES:raise ValueError('Too many samples')
        elif frame.get('kind')=='closed':
            if type(frame.get('sample_count')) is not int or frame['sample_count']!=len(samples):raise ValueError('Closed sample count differs')
            closed=frame
        else:raise ValueError('Unexpected frame kind')
    complete=closed is not None and not trailing
    if require_closed and not complete:raise ValueError('Sampler never closed')
    return dict(ready=ready,samples=samples,closed=closed,stream_complete=complete,trailing_bytes_hex=trailing.hex())
