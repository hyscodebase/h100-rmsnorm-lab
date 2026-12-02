"""Literal three-backend experiment design and frozen-order checks."""
from collections import Counter
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BACKENDS=('qualified_cpp','four_physical','two_physical')


def load():
    plan=json.loads((HERE/'design.json').read_bytes());validate(plan);return plan


def validate(p):
    if type(p.get('registered')) is not bool:
        raise ValueError('Registration state must be an explicit boolean')
    expected_phase = 'registered_runtime' if p['registered'] else 'prospective_design_only'
    if p.get('phase') != expected_phase:
        raise ValueError('Plan phase and registration state disagree')
    w=p['workload'];t=p['timing'];pilot=p['pilot']
    expected_storage = 72*(1<<30) + 36*(1<<20)
    if (w['rows']!=2048 or w['full_validation_rows']!=2048 or w['width']!=4096
            or w['pools']!=[1,64,1152] or w['persistent_output_bytes']!=expected_storage
            or w['minimum_free_bytes']!=4*(1<<30) or w['same_output_addresses_for_all_timed_backends'] is not True
            or w['reference_output_group']==w['timed_output_group'] or w['untimed_reference_separate'] is not True
            or w['full_outputs_and_tail_every_period'] is not True or w['reset_plus_normalization'] is not True
            or w.get('guard_rows_per_output')!=1 or w.get('guard_pattern_bf16_bits')!='3f80'):
        raise ValueError('Common-output/full-validation workload differs')
    if (t['seeds']!=list(range(9701,9719)) or t['units']!=54 or t['periods_per_unit']!=6
            or t['periods']!=324 or pilot['seed']!=9700 or pilot['conditions']!=9 or pilot['r8_samples_per_condition']!=5):
        raise ValueError('Prospective input grid differs')
    if set(p['backends'])!=set(BACKENDS):raise ValueError('Three qualified implementation roles required')
    evidence=p.get('selection_evidence')
    if (not isinstance(evidence,list) or len(evidence)!=1 or not isinstance(evidence[0],dict)
            or evidence[0].get('path')!='results/packing-three-way-2048/summary.json'
            or evidence[0].get('expected_study_id')!='same-output-2048-three-backend-20261203'
            or evidence[0].get('successful_timing_units')!=18
            or evidence[0].get('observed_admitted_periods')!=108
            or not isinstance(evidence[0].get('sha256'),str) or len(evidence[0]['sha256'])!=64
            or not isinstance(evidence[0].get('publication_revision'),str)
            or len(evidence[0]['publication_revision'])!=40):
        raise ValueError('The prior completed 2048-row cohort must be the single pinned selection evidence')
    cpp=p['backends']['qualified_cpp']
    if (cpp['operator']!='torch.ops._C.fused_add_rms_norm'
            or cpp['extension_sha256']!='86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a'
            or cpp['upstream_revision']!='62d4bc3c7e33b1b6c906e233e6af2d3506c482ca'
            or cpp['same_operator_as_untimed_reference'] is not True):
        raise ValueError('Qualified C++ reference/timed identity differs')
    for name,warps,regs,cubin in (
            ('four_physical',4,56,'495862213228f5dc88854ae3b31d76e86f38dd6f77e0843e368d053b2cf12873'),
            ('two_physical',2,96,'e2e2085c38de51ed9806b947d8701233e312efc03ac7f8d35c3bd315090b1901')):
        b=p['backends'][name]
        if (b['num_warps']!=warps or b['n_regs']!=regs or b['n_spills']!=0 or b['cubin_sha256']!=cubin):
            raise ValueError('Original Triton identity differs')
    expected=set(itertools.permutations(BACKENDS))
    for pool in w['pools']:
        sequences=[]
        for seed in t['seeds']:
            item=t['orders'][str(seed)]
            if sorted(item['pool_order'])!=w['pools']:raise ValueError('Pool order is not a permutation')
            order=item['backends_by_pool'][str(pool)]
            if len(order)!=6 or set(order[:3])!=set(BACKENDS) or order[3:]!=list(reversed(order[:3])):
                raise ValueError('Period sequence must be permutation then reverse')
            sequences.append(order)
        cycles=len(t['seeds'])//len(expected)
        if len(t['seeds'])%len(expected) or Counter(tuple(s[:3]) for s in sequences)!=Counter({perm:cycles for perm in expected}):raise ValueError('Every first-half permutation must appear equally often per pool')
        for position in range(6):
            if Counter(s[position] for s in sequences)!=Counter({b:len(t['seeds'])//3 for b in BACKENDS}):
                raise ValueError('Backend position imbalance')
        transitions=Counter((a,b) for s in sequences for a,b in zip(s,s[1:]))
        if any(transitions[a,b]!=(cycles*(2 if a==b else 4)) for a in BACKENDS for b in BACKENDS):
            raise ValueError('Treatment adjacency imbalance')
    for position in range(3):
        if Counter(t['orders'][str(s)]['pool_order'][position] for s in t['seeds'])!=Counter({q:len(t['seeds'])//3 for q in w['pools']}):
            raise ValueError('Pool position imbalance')
    if p['registered']:
        registration = p.get('registration')
        if not isinstance(registration, dict):
            raise ValueError('Registered plan requires reviewed evidence bindings')
        if registration.get('selection_evidence') != p.get('selection_evidence'):
            raise ValueError('Registered plan must bind the completed prior 2048-row selection evidence')
        parent = registration.get('preceding_current_c')
        if not isinstance(parent, dict) or parent.get('path') != 'results/packing-current-c-rows/summary.json':
            raise ValueError('Registered plan must bind the published current-C cohort')
        source_pin = registration.get('three_way_source_pin')
        if not isinstance(source_pin, dict) or source_pin.get('path') != 'results/packing-three-way-2048-replication/SOURCE_PIN.json':
            raise ValueError('Registered plan must bind its own published source pin')
    return p


def require_executable(p):
    validate(p)
    if p.get('registered') is not True:raise ValueError('Unregistered: native and GPU execution blocked')
    return p


if __name__=='__main__':
    p=load();print(json.dumps(dict(
        status='REGISTERED_PLAN_CHECK_ONLY' if p['registered'] else 'PROSPECTIVE_DESIGN_CHECK_ONLY',
        registered=p['registered'],phase=p['phase'],study_id=p['study_id'],
        units=p['timing']['units'],periods=p['timing']['periods'],
        gpu_queried=False,gpu_executed=False)))
