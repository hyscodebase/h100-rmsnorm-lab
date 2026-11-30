"""Run portable CPU-only synthetic checks for the factorial report.

Run from any directory with Python 3.11 or later. No third-party packages are
required. All fabricated records, receipts, source pins and report exports live
inside a private TemporaryDirectory and are deleted after the checks.

Selection evidence, source-pin resolution and campaign.validate/OLD_VALIDATE are
explicitly stubbed. Current configuration, constructor-request, replay-probe and
CPU-envelope checks still run. This script verifies reporting arithmetic and
export/state behavior. It provides no GPU measurements, numerical correctness
proof, frozen-source verification or prior-study selection evidence.
"""
import copy
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def expect_raises(fn, fragment):
    try:
        fn()
    except ValueError as exc:
        assert fragment in str(exc), (fragment, str(exc))
    else:
        raise AssertionError('expected rejection: ' + fragment)


def main():
    sys.path.insert(0, str(HERE))
    import report as m
    c, r = m.c, m.r
    result_dir = ROOT / 'results/wait-replay-factorial'
    results_existed = result_dir.exists()
    # Fix a single 3328/R8 fixture independently of the actual draft/final selection.
    fixture_plan = copy.deepcopy(c.PLAN)
    fixture_plan.update(registered=False, shapes=[[3328, 4096]], qualification_seed=6400,
                        timing_seeds=[6401, 6402, 6403, 6404], modes=list(m.ARMS),
                        optional=[], period_seconds=60, warmup_seconds=1,
                        cpu_per_row_ratio_ceiling=.5, wall_rate_ratio_floor=.99, cuda_rate_ratio_floor=.99)
    fixture_plan['selection'].update(state='provisional', selected_replays={'r3328-w4096': 8})
    fixture_plan['primary'] = [[arm, 3328, 4096, seed]
                               for seed, order in zip(fixture_plan['timing_seeds'], fixture_plan['williams_rows'])
                               for arm in order]
    c.PLAN = fixture_plan

    def forbidden_runtime_action(*args, **kwargs):
        raise AssertionError('GPU execution/transport is forbidden in this CPU-only synthetic smoke')

    c.run = c.transfer = r.transfer = r.run_one = forbidden_runtime_action
    rows, width = c.PLAN['shapes'][0]
    base = []
    for seed in c.PLAN['timing_seeds']:
        for label, backend in m.BACKENDS:
            for arm, y in zip(m.ARMS, [40, 25, 20, 10]):
                base.append(dict(rows=rows, width=width, seed=seed, backend=backend, backend_label=label,
                                 arm=arm, thread_cpu_seconds_per_row=y/1e9, normalized_rows=100,
                                 thread_cpu_seconds=y/1e7, process_cpu_seconds_per_row=80/1e9,
                                 wall_rows_s=100., cuda_rows_s=100., replays_per_stream=32 if arm in 'AB' else 8,
                                 requested_wait_policy='blocking' if arm in 'BD' else 'spin'))
    primary, factorial, screen = m.outcomes(base)
    assert len(primary) == len(factorial) == 8
    assert screen[0]['outcome'] == 'passes'
    assert all(math.isclose(v['cpu_per_row_ratio'], .25) for v in primary)
    assert all(math.isclose(v['interaction_ns_per_row'], 5.) for v in factorial)
    assert m.outcomes([v for v in base if not (v['seed'] == 6404 and v['arm'] == 'C')])[2][0]['outcome'] == 'pending'
    for field, value in [('thread_cpu_seconds_per_row', 40/1e9), ('wall_rows_s', 98.), ('cuda_rows_s', 98.)]:
        changed = copy.deepcopy(base)
        next(v for v in changed if v['arm'] == 'D')[field] = value
        assert m.outcomes(changed)[2][0]['outcome'] == 'does not pass'
    zero = copy.deepcopy(base)
    next(v for v in zero if v['arm'] == 'A')['thread_cpu_seconds_per_row'] = 0.
    assert m.outcomes(zero)[2][0]['outcome'] == 'not evaluable'
    expect_raises(lambda: m.outcomes([*base, base[0]]), 'Duplicate')
    expect_raises(lambda: m.audit(), 'registered=false')
    print('PASS direct primary/factorial thresholds, missing C, each separate criterion, zero denominator and duplicate guard')

    with tempfile.TemporaryDirectory(prefix='h100-factorial-SYNTHETIC-') as temp:
        root = Path(temp).resolve()
        c.ROOT = root
        c.OUT = root / 'results/wait-replay-factorial'
        c.PIN = c.OUT / 'source-pin.json'
        r.PIN = root / 'synthetic-historical-pin.json'
        r.RAW = c.OUT / 'raw'
        r.MARKER = root / 'PRIVATE-paused-marker'
        m.__file__ = str(root / 'SYNTHETIC-report-copy.py')
        Path(m.__file__).write_bytes((HERE / 'report.py').read_bytes())
        c.OUT.mkdir(parents=True)
        c.PIN.write_text('{"fixture":"SYNTHETIC"}')
        r.PIN.write_text('{"fixture":"SYNTHETIC"}')
        c.PLAN = copy.deepcopy(fixture_plan)
        c.PLAN['registered'] = True
        c.PLAN['selection']['state'] = 'final'
        c.PLAN['selection'].update(reviewed_source_revision='d'*40, reviewed_summary_sha256='e'*64, reviewed_primary_sha256='f'*64)
        # CPU-only selection stub. Prior GPU evidence and publication Git blobs are not validated here.
        c.verify_selection_evidence = lambda: dict(c.PLAN['selection']['selected_replays'])
        evidence = root / 'results/replay-strategy'
        evidence.mkdir(parents=True)
        for name in ('summary.json', 'primary.csv', 'source-pin.json'):
            (evidence/name).write_text('PRIVATE SYNTHETIC SELECTION INPUT\n')
        controller = {}
        for name in c.CONTROL_NAMES:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('PRIVATE SYNTHETIC SOURCE FIXTURE\n')
            controller[name] = r.ev.sha(target.read_bytes())
        campaign_revision = 'a' * 40
        # CPU-only source transport stub. These fixture digests do not certify any frozen source.
        c.campaign_sources = lambda: (campaign_revision, controller, 'b' * 40, {'synthetic-source': 'c' * 64}, {})
        def synthetic_validate(rows, width, seed, record, qualification):
            # Replaces c.validate and its OLD_VALIDATE numerical/source/anchor audit.
            # Only current configuration, flags, replay probes and envelope checks run.
            c.verify_diagnostics(record['result'], c.MODE, rows, width)
            c.verify_configuration(record['result'], c.MODE, rows, width, seed)

        c.validate = synthetic_validate
        r.qualification_bytes = lambda rows, width, seed: None
        for directory in ('records', 'attempts'):
            (r.RAW / directory).mkdir(parents=True)

        def envelope(kind, begin_s, seconds, thread_ns):
            start = round(begin_s * 1e9)
            wall_ns = round(seconds * 1e9)
            inner = dict(scope=c.contract.INNER_SCOPE, kind=kind,
                         wall_start_ns=start-1000, wall_end_ns=start+wall_ns+1000, wall_ns=wall_ns+2000,
                         thread_cpu_start_ns=10000, thread_cpu_end_ns=10000+thread_ns, thread_cpu_ns=thread_ns,
                         process_cpu_start_ns=10000, process_cpu_end_ns=10000+2*wall_ns, process_cpu_ns=2*wall_ns)
            outer = dict(inner, scope=c.contract.OUTER_SCOPE)
            for clock in ('wall', 'thread_cpu', 'process_cpu'):
                outer[clock+'_start_ns'] -= 100
                outer[clock+'_end_ns'] += 100
                outer[clock+'_ns'] += 200
            return inner, outer

        def make_result(arm, rows, width, seed):
            config = c.arm_configuration(arm, rows, width)
            work = config['replay_contract']
            fingerprints = dict(weight_sha256=f'synthetic-weight-{seed}',
                                projection_weight_sha256=[f'synthetic-projection-{seed}'],
                                stream_input_sha256=[[f'synthetic-input-x-{seed}', f'synthetic-input-r-{seed}']])
            result = dict(numerical=dict(source_fingerprints=fingerprints, graph_checks={}),
                          configuration_contract=config, replay_contract=work,
                          diagnostics=dict(mode='window_only', burst_cpu=None, burst_stages=None, windows=[]),
                          event_wait=dict(policy=config['wait_policy'], end_event_requests=[config['end_event_constructor']]),
                          qualification_replay_checks=[], timing=None,
                          qualification_nvml=dict(slots=[]), gate_passed=True)
            if seed == c.PLAN['qualification_seed']:
                for backend in (r.d.chain.REFERENCE, *r.d.chain.BACKENDS):
                    checks = {'SYNTHETIC': True}
                    result['numerical']['graph_checks'][backend] = checks
                    result['qualification_replay_checks'].append(dict(
                        backend=backend, requested_replays=1, executed_replays=work['replays_per_stream_per_burst'],
                        streams=8, normalized_rows=work['normalized_rows_per_burst'], cuda_ms=10.,
                        post_graph_checks_sha256=r.ev.sha(r.ev.canonical(checks))))
                return result
            timing = dict(blocks=[], order=[[m.SPLIT,m.FUSED], [m.FUSED,m.SPLIT]],
                          median_rows_per_second={}, telemetry=dict(slots=[]))
            result['timing'] = timing
            y = dict(A=40, B=25, C=20, D=10)[arm]
            begin = 1.
            for turn, order in enumerate(timing['order']):
                for position, backend in enumerate(order):
                    burst_count = 32 // work['replays_per_stream_per_burst']
                    block = dict(backend=backend, round=turn, position=position, id=len(timing['blocks']),
                                 started_utc='2026-12-01T00:00:00+00:00', finished_utc='2026-12-01T00:01:01+00:00')
                    for kind, seconds in [('warmup', 1.25), ('measured', 60.25+turn)]:
                        count = 1 if kind == 'warmup' else burst_count
                        norm = count * work['normalized_rows_per_burst']
                        scientific = dict(start_s=begin, end_s=begin+seconds, wall_seconds=seconds,
                                          cuda_ms=(seconds-.1)*1000, normalized_rows=norm,
                                          attempted_graphs=count*work['cuda_graph_launches_per_burst'],
                                          completed_graphs=count*work['cuda_graph_launches_per_burst'],
                                          bursts=[dict(start_s=begin+i*seconds/count, end_s=begin+(i+1)*seconds/count)
                                                  for i in range(count)])
                        inner, outer = envelope(kind, begin, seconds, norm*y)
                        scientific.update(cpu_envelope=inner, wrapper_cpu_envelope=outer)
                        window = dict(sequence=len(result['diagnostics']['windows']), kind=kind,
                                      minimum_seconds=1 if kind=='warmup' else 60, origin_perf_counter_s=0,
                                      wall_seconds=seconds, cuda_ms=scientific['cuda_ms'], normalized_rows=norm,
                                      cgroup_before={}, cgroup_after={}, native_burst_before=True, native_burst_after=True,
                                      cpu_envelope=inner, wrapper_cpu_envelope=outer)
                        result['diagnostics']['windows'].append(window)
                        if kind == 'warmup':
                            block['warmup'] = scientific
                        else:
                            block.update(scientific)
                        begin += seconds + 1
                    timing['blocks'].append(block)
            for _, backend in m.BACKENDS:
                timing['median_rows_per_second'][backend] = m.median([
                    b['normalized_rows']/b['wall_seconds'] for b in timing['blocks'] if b['backend']==backend])
            return result

        start = datetime(2026,12,1,tzinfo=timezone.utc)
        jobs = list(c.jobs())
        for index, (arm, rows, width, seed) in enumerate(jobs):
            key = c.key(arm,rows,width,seed)
            token = f'{index+1:032x}'
            record = dict(key=key, mode=arm, status='measured', attempt=token, result=make_result(arm,rows,width,seed),
                          started_utc=(start+timedelta(minutes=index*6)).isoformat(),
                          finished_utc=(start+timedelta(minutes=index*6+5)).isoformat(),
                          campaign_revision=campaign_revision,
                          controller_manifest_sha256=r.ev.sha(r.ev.canonical(controller)))
            data = r.ev.canonical(record)+b'\n'
            path = r.RAW/'records'/(key+'.json')
            path.write_bytes(data)
            receipt = dict(key=key, status='closed', origin='computed', cache_only=False,
                           attempt=token, producing_attempt=token, record_sha256=r.ev.sha(data))
            (r.RAW/'attempts'/(key+'-'+token+'.json')).write_bytes(r.ev.canonical(receipt))
        tables, summary, inventory = m.audit()
        expected_counts = {'units.csv':20, 'primary.csv':8, 'factorial.csv':8, 'arm-rates.csv':32,
                           'orders.csv':32, 'windows.csv':128, 'periods.csv':64, 'qualification-probes.csv':12}
        for name, count in expected_counts.items():
            assert len(tables[name]) == count, (name, len(tables[name]), count)
        assert all(row['process_cpu_seconds'] > row['inner_wall_seconds'] for row in tables['periods.csv'])
        assert all(math.isclose(row['cpu_per_row_ratio'], .25) for row in tables['primary.csv'])
        assert all(math.isclose(row['interaction_ns_per_row'], 5., abs_tol=1e-12) for row in tables['factorial.csv'])
        assert summary['primary_screen'][0]['outcome'] == 'passes'
        assert m.build()['state'] == 'complete'
        assert m.build(verify=True)['state'] == 'complete'
        (c.OUT/'primary.csv').write_bytes((c.OUT/'primary.csv').read_bytes()+b'corrupt')
        expect_raises(lambda:m.build(verify=True), 'primary.csv')
        m.build()
        # Remove last timing arm plus receipt and exercise a pending/paused/closed/resume lifecycle.
        arm, rows, width, seed = jobs[-1]
        key = c.key(arm,rows,width,seed)
        (r.RAW/'records'/(key+'.json')).unlink()
        for path in (r.RAW/'attempts').glob(key+'-*.json'):
            path.unlink()
        assert m.build()['state'] == 'collecting'
        r.MARKER.touch()
        assert m.build()['state'] == 'paused'
        r.MARKER.unlink()
        assert m.build(verify=True)['state'] == 'paused'
        assert m.build()['state'] == 'collecting'
        assert m.build(closed=True)['state'] == 'closed'
        assert m.build(verify=True)['state'] == 'closed'
        assert m.build()['state'] == 'collecting'
        assert m.build(verify=True)['primary_screen'][0]['outcome'] == 'pending'
        print('PASS private complete20 synthetic audit/export/verify, exact expected counts, processCPU>wall, tamper rejection, incomplete19 pause/resume/close preservation')
    if not results_existed:
        assert not result_dir.exists(), 'synthetic smoke created a repository scientific results directory'
        print('PASS repository results/wait-replay-factorial remains absent')
    print('PASS private fixtures removed. No synthetic repository exports, GPU execution or network call.')


if __name__ == '__main__':
    main()
