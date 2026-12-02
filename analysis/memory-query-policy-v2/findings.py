"""Final findings for the fully closed query-policy cohort; no launch API."""
import csv
import json
from pathlib import Path
import statistics

import diagnostic
import call_context

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/memory-query-policy-v2'


def main():
    summary,records=diagnostic.verified_snapshot()
    if summary['dataset_state']!='complete' or len(records)!=18 or summary['observed_admitted_periods']!=72:
        raise ValueError('Final findings require all18units/72periods')
    for folder,outputs in (('diagnostic-audit',diagnostic.build()),('call-context',call_context.build())):
        for name,raw in outputs.items():
            if (BASE/folder/name).read_bytes()!=raw:raise ValueError('Auxiliary export differs: '+name)
    audit=json.loads((BASE/'diagnostic-audit/inventory.json').read_bytes())
    primary=list(csv.DictReader((BASE/'primary.csv').open()))
    points=[s for r in records for p in r['periods'] for s in p['telemetry']['samples']]
    valid=[s for s in points if s['status']=='valid']
    memory=[s['memory_used_bytes'] for s in valid if s.get('memory_used_bytes') is not None]
    omitted=[s for s in points if s['sample_profile']=='omit_memory_info']
    if any(s.get(k) is not None for s in omitted for k in ('memory_used_bytes','memory_total_bytes','memory_free_bytes')):
        raise ValueError('Omission values are not explicitly null')
    d=summary['recommendations'][0]
    text='# 같은 독립 프로세스에서 메모리 조회 정책 비교\n\n'
    text+='새8201..8206 시드 × 풀1/64/1152의 **18/18조건·72/72구간**을 수집했다. 두 방식 모두 초기화된 독립 프로세스다. A는 전체 scalar 조회, B는 실시간 메모리 정보 조회만 생략한다. 원래4packing 정규화·reset 바이너리,2048×4096 BF16,72GiB 할당과 동일R8 작업을 유지하고 모든 측정 전후 전체 출력을 비교했다.\n\n'
    text+='| 정책 | 구간 | 공통3항목 시작/상태/공백 통과 | 공통3항목 수명주기·종료경계까지 통과 | 기존 전체 메모리 엄격 기준 통과 | 내부 시작 공백 >1.5초 | 조회 종료의 구간 초과 | 유효 profile 포인트 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for g in audit['groups']:
        text+=f"| {g['profile']} | {g['periods']} | {g['common_complete_periods']} | {g['common_operational_periods']} | {g['strict_eligible_periods']} | {g['internal_gaps_over_1_5_seconds']} | {g['query_end_overruns']} | {g['valid_points']} |\n"
    text+='\nB는 사용·전체·여유 메모리 바이트를 **null**로 남긴다. 따라서 공통 사용률·전력·온도 기준을 통과해도 기존 전체 메모리 기준은 통과하지 않는다. 누락 값을0·이전 값·보간으로 채우지 않았으며, 원시 호출 로그에서도 B의 메모리 조회가 없음을 검사했다. 이는 제공하는 정보가 줄어드는 대가를 가진 별도 계측 정책이다.\n\n'
    text+='| 풀 | 짝지은 조건 | 생략/전체 wall 처리량 비율 중앙값 [최소,최대] | CUDA 이벤트 비율 중앙값 [최소,최대] |\n| ---: | ---: | ---: | ---: |\n'
    for pool in (1,64,1152):
        rows=[r for r in primary if int(r['pool'])==pool]
        def fmt(clock):
            values=[float(r[clock+'_ratio_B_over_A']) for r in rows]
            return f'{statistics.median(values):.6f} [{min(values):.6f},{max(values):.6f}]'
        text+=f'| {pool} | {len(rows)}/6 | {fmt("wall")} | {fmt("cuda")} |\n'
    yes=lambda v:'통과' if v else '미충족'
    text+=f"\n사전 등록한 좁은 정책 기준은 B36구간 전체의 공통3항목·수명주기·종료경계 **{yes(d['all36omission_periods_common_field_eligible'])}**, 모든18조건의 두 시계 비율≥0.99 **{yes(d['all18pairs_both_ratios_at_least_0_99'])}**, 전체 출력·메모리 여유 **{yes(d['all_exact'] and d['headroom_passed'])}**로, 전체 좁은 정책 판정은 **{yes(d['eligible'])}**다. 이 판정은 기존 전체 메모리 계측의 채택이나 서빙 기본값 권고가 아니다. 결과에 따라 기준이나 작업량을 바꾸지 않았다.\n\n"
    text+='![모든 조건의 처리량 비율](figures/paired-query-throughput.png)\n\n![공통 기준과 전체 메모리 기준의 구분](figures/query-coverage-components.png)\n\n'
    util=[s['utilization_percent'] for s in valid]
    text+=f"측정 CUDA 이벤트 합은 **{summary['total_admitted_cuda_event_seconds']/60:.3f}분**, wall 합은 **{summary['total_admitted_period_wall_seconds']/60:.3f}분**이다. **{audit['R8_bursts']:,}개 R8**를 모두 보존했다. 유효 profile 포인트 **{len(valid):,}개**의 사용률 포인트 중앙값은 **{statistics.median(util):g}%**다. 실제 메모리 관측 **{len(memory):,}개**는 전체 조회 A에서 왔으며 최대 **{max(memory)/(1<<30):.3f}GiB**다. 이 값은 B의 연속 메모리 사용량, 전체 세션의 시간 가중 사용률 또는 에너지를 뜻하지 않는다. 할당·여유 메모리 검사는 측정 밖의 별도 시각에 수행했다.\n\n"
    text+='V1의8101/pool1 실행은 GPU에서4구간을 정상 종료했지만 로컬 전체 레코드 검증이3항목 형식에 네 번째 항목을 참조해 IndexError를 냈다. 원래25개 소스와45개 실패/전송/다운로드 파일을 보존했고 해당4구간은 본 V2의72구간에 합산하지 않았다. V2는 같은 비음수 규칙을 선택된 모든 필드에 적용하는 수정과 회귀 검사를 거쳤다. 별도 소스·서버·native 검증, 새8200 파일럿과 새8201..8206 입력을 사용했으며 기존 GPU 출력을 재실행하지 않았다. [원래 오류와 보존 자료](../memory-query-policy/ADMISSION_FAILURE.md)는 파일만으로 재현할 수 있다.\n\n'
    context=json.loads((BASE/'call-context/inventory.json').read_bytes())
    text+='| 정책 | 측정 시작 표본에 대응한 함수 | 호출 래퍼 수 | 중앙값 / 최대 초 |1.5초 초과 래퍼 |\n| --- | --- | ---: | ---: | ---: |\n'
    for g in context['groups']:
        if g['context']!='sample_start_inside_period':continue
        values=g['envelopes']
        text+=f"| {g['profile']} | {g['function']} | {values['n']} | {values['median']:.6g} / {values['maximum']:.6g} | {g['envelopes_over_1_5_seconds']} |\n"
    text+='\n이 표는 raw call log와 표본의 정확한 대응으로 만든 기술 통계다.1.5초 초과 **함수 래퍼 수**는 사전 기준의 **표본 시작 공백 수**와 다른 항목이며 새로운 제외·채택 기준으로 사용하지 않는다. 시작 전 초기화·측정 밖·종료 호출도 별도 보존한다.\n\n'
    text+='호스트 호출 래퍼에는 Python·로그 쓰기·스케줄링·네이티브 호출이 포함된다. 조회 정책은 스케줄과 드라이버 상호작용도 바꾸므로, 단일 API/GIL/드라이버 원인을 분리해 증명하지 않는다. 부모 CPU는 두 별도 reader를 포함하지 않으며 reader·전체 프로세스 계수의 범위도 구분한다. 총 CPU 절감·독립 표본 CI·에너지·하드웨어 카운터 또는 서빙 성능 주장을 만들지 않는다. 한H100·고정 소프트웨어·합성 작업의 기술적 결과다.\n\n'
    text+='[과학적 재구성](REPORT.md) · [방법·자원·모든 R8·실행 시각](diagnostic-audit/README.md) · [원시 호출/표본 대응](call-context/README.md) · [원래 실패의 파일 검증·재현](../../analysis/memory-query-policy-v2/failure_audit.py) · [완전 오프라인 검증 ZIP](../../output/bundles/memory-query-policy-v2-complete.zip) · [PR118](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/118)\n'
    (BASE/'OBSERVATIONS.md').write_text(text)
    print(json.dumps(dict(status='pass',units=18,periods=72,common_policy_eligible=d['eligible'],memory_observations=len(memory),valid_profile_points=len(valid))))


if __name__=='__main__':main()
