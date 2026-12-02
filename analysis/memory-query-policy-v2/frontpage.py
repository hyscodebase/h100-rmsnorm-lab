"""Add the final scoped policy result to README and GOAL after visual QA."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/memory-query-policy-v2'


def main():
    s=json.loads((BASE/'summary.json').read_bytes());a=json.loads((BASE/'diagnostic-audit/inventory.json').read_bytes())
    if s['dataset_state']!='complete' or s['successful_timing_units']!=18 or s['observed_admitted_periods']!=72:
        raise ValueError('Final front page requires complete18/72 cohort')
    f=json.loads((BASE/'figures/FIGURE_MANIFEST.json').read_bytes())
    if f.get('visual_qa_completed') is not True:raise ValueError('Inspect final figures first')
    d=s['recommendations'][0];b=next(g for g in a['groups'] if g['backend']=='B')
    outcome='met' if d['eligible'] else 'did not meet'
    block=f'''**Latest query-policy study completed18/18 conditions and72periods.** Omitting live memory-information polling in an otherwise identical independent reader process passed **{b['common_operational_periods']}/36 common utilization/power/temperature periods**. The complete narrower policy criterion **{outcome}** its all36-period,all18 paired-rate>=.99,exactness/headroom requirements. Memory bytes remain explicitly null; B does not satisfy the earlier full-memory criterion. [Final findings and tradeoff](results/memory-query-policy-v2/OBSERVATIONS.md) · [Every period and raw reconstruction](results/memory-query-policy-v2/REPORT.md) · [Complete portable ZIP](output/bundles/memory-query-policy-v2-complete.zip)

![Common versus full-memory coverage for all72periods](results/memory-query-policy-v2/figures/query-coverage-components.png)

Both profiles use the same original four-packing/reset,2048x4096 BF16,72GiB allocation and pilot-frozenR8 work. Device-memory observations come from full-query A; none are cached or zero-filled for B. This is a narrower information service, not full-telemetry repair, isolated API/GIL/driver cause, energy saving or engine-default recommendation. V1's local3-field schema failure and four closed unadmitted periods are preserved separately; V2 used new source/native qualification,pilot and fresh8201..8206 inputs. [Original failure](results/memory-query-policy/ADMISSION_FAILURE.md) · [Reproducible failure audit](analysis/memory-query-policy-v2/failure_audit.py) · [Resource/burst inventory](results/memory-query-policy-v2/diagnostic-audit/README.md)

'''
    p=ROOT/'README.md';text=p.read_text();needle='**Latest sampler diagnostic completed'
    if '**Latest query-policy study completed' in text:raise ValueError('Front page already contains this cohort')
    if needle not in text:raise ValueError('Previous first-page result missing')
    p.write_text(text.replace(needle,block+'**Sampler diagnostic completed',1))
    p=ROOT/'GOAL.md';lines=p.read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('| 실시간 메모리 조회 유무의 같은 프로세스 정책 비교 |'):
            yes='통과' if d['eligible'] else '미충족'
            lines[index]=f'| 실시간 메모리 조회 유무의 같은 프로세스 정책 비교 | 완료 ·V2 18/18 | 원래4packing·2048행·72GiB·고정R8로72구간을 수집했다. B의 공통3항목·수명주기·종료경계 통과는{b["common_operational_periods"]}/36이며 전체 좁은 정책 판정은{yes}다. 메모리는null이고 기존 전체 기준은미충족이다. V1의4물리구간은 형식검증 오류 후 미승인 보존했고 V2는 별도 소스/native/새파일럿·새입력으로 수행했다. [결과·정보 손실](results/memory-query-policy-v2/OBSERVATIONS.md) · [완전 ZIP](output/bundles/memory-query-policy-v2-complete.zip) · [PR118](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/118) |'
            break
    else:raise ValueError('Current GOAL row missing')
    p.write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='pass',units=18,periods=72,narrow_policy_eligible=d['eligible'],B_common_periods=b['common_operational_periods'])))


if __name__=='__main__':main()
