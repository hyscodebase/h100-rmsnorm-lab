"""Final-only Korean findings from the closed scientific and auxiliary exports."""
import csv
import io
import json
from pathlib import Path
import statistics

import diagnostic
import call_context

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/process-sampler-diagnostic'


def main():
    summary,records=diagnostic.verified_snapshot()
    if summary['dataset_state']!='complete' or len(records)!=18 or summary['observed_admitted_periods']!=72:
        raise ValueError('Final observations require all18units/72periods')
    for folder,outputs in (('diagnostic-audit',diagnostic.build()),('call-context',call_context.build())):
        for name,raw in outputs.items():
            if (BASE/folder/name).read_bytes()!=raw:raise ValueError('Auxiliary export differs: '+name)
    audit=json.loads((BASE/'diagnostic-audit/inventory.json').read_bytes())
    calls=json.loads((BASE/'call-context/inventory.json').read_bytes())
    primary=list(csv.DictReader((BASE/'primary.csv').open()))
    points=[s for r in records for p in r['periods'] for s in p['telemetry']['samples']]
    valid=[s for s in points if s['status']=='valid']
    lifecycle=list(csv.DictReader((BASE/'diagnostic-audit/lifecycle.csv').open()))
    life=sorted(lifecycle,key=lambda r:float(r['started_utc']))
    gaps=[float(b['started_utc'])-float(a['supervisor_closed_utc']) for a,b in zip(life,life[1:])]
    assert all(g>=0 for g in gaps)
    text='# 동일 GPU 작업의 스레드·프로세스 계측 진단\n\n'
    text+='새 입력 시드6개 × 풀3개, **18/18조건·72/72구간**을 모두 수집했다. 두 방식은 같은 원래4packing 정규화·reset 바이너리,2048×4096 BF16,72GiB 할당,1152 reset/norm 쌍의 그래프와R8/B79 작업을 실행했다. 비교하는 요소는 초기화된 동일 프로세스 스레드(A)와 독립 프로세스(B)의 계측 배치이며, 현재 C++는 비계측 정확성 기준이다.\n\n'
    text+='| 방식 | 구간 | 원래 시작/상태/공백 기준 통과 | 정상 수명주기 | 추가 종료경계까지 통과 | 내부 시작 공백 >1.5초 | 조회 종료의 구간 초과 | 유효 포인트 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for g in audit['groups']:
        text+=f"| {g['method']} | {g['periods']} | {g['legacy_complete_periods']} | {g['lifecycle_qualified_periods']} | {g['strict_eligible_periods']} | {g['internal_gaps_over_1_5_seconds']} | {g['query_end_overruns']} | {g['valid_points']} |\n"
    text+='\n| 풀 | 짝지은 조건 | 프로세스/스레드 wall 처리량 비율 중앙값 [최소,최대] | CUDA 이벤트 비율 중앙값 [최소,최대] |\n| ---: | ---: | ---: | ---: |\n'
    for pool in (1,64,1152):
        selected=[r for r in primary if int(r['pool'])==pool]
        def fmt(clock):
            v=[float(r[clock+'_ratio_B_over_A']) for r in selected]
            return f'{statistics.median(v):.6f} [{min(v):.6f},{max(v):.6f}]'
        text+=f'| {pool} | {len(selected)}/6 | {fmt("wall")} | {fmt("cuda")} |\n'
    decision=summary['recommendations'][0]
    text+=f"\n모든18조건의 두 시계 처리량 비율≥0.99 요소는 **{decision['all18pairs_both_ratios_at_least_0_99']}**, 전체 출력 정확성과 메모리 여유 요소는 **{decision['all_exact'] and decision['headroom_passed']}**다. 그러나 프로세스36구간 전체가 엄격한 계측 조건을 통과해야 하는 요소는 **{decision['all36process_periods_strictly_eligible']}**이므로 전체 권고는 **{decision['eligible']}**다. 이 기준은 커널 변경의5% 성능 기준과 구분된다. 결과가 나온 뒤 기준을 바꾸거나 불리한 구간을 제거하지 않았다.\n\n"
    text+='![전체 조건의 처리량 비율](figures/paired-method-throughput.png)\n\n![계측 기준을 구분한 전체72구간](figures/method-coverage-components.png)\n\n'
    text+='긴 호출 관측의 위치는 실제 호출 로그와 READY·표본 프레임의 함수별 구간을 정확히 대응해 확인했다. 다음 표는 측정구간 안에서 시작한 표본에 포함된 메모리 조회 호스트 래퍼이며, 초기화·종료·구간 밖 표본은 별도 그룹으로 모두 보존했다.\n\n'
    text+='| 방식 | 래퍼 수 | 중앙값(초) | 최대(초) | >1.5초 래퍼 |\n| --- | ---: | ---: | ---: | ---: |\n'
    for g in calls['groups']:
        if g['context']=='sample_start_inside_period' and g['function']=='nvmlDeviceGetMemoryInfo':
            d=g['envelopes'];text+=f"| {g['method']} | {d['n']} | {d['median']:.6g} | {d['maximum']:.6g} | {g['envelopes_over_1_5_seconds']} |\n"
    util=[s['utilization_percent'] for s in valid]
    memory=[s['memory_used_bytes'] for s in valid]
    text+=f"\n확인한 측정 CUDA 이벤트 합은 **{summary['total_admitted_cuda_event_seconds']/60:.3f}분**, 측정 wall 합은 **{summary['total_admitted_period_wall_seconds']/60:.3f}분**이다. 총 **{audit['R8_bursts']:,}개 R8**를 빠짐없이 저장했다. 유효 NVML 포인트는 **{len(valid):,}개**, 그 사용률 포인트 중앙값은 **{statistics.median(util):g}%**, 최대 메모리 관측값은 **{max(memory)/(1<<30):.3f}GiB**다. 이 값들은 측정구간의 포인트 요약이며 전체 세션의 시간 가중 사용률이나 에너지 소비가 아니다.\n\n"
    text+=f"기록된 이전 supervisor 종료부터 다음 실행 시작까지의 최대 간격은 **{max(gaps):.3f}초**다. 두 번째 단위에서 원래 SSH255 후 이미 정상 종료된 원자료만 읽어 복구한 이력을 포함한다. 원 연결 실패 바이트와 후속 읽기 명령·해시·시각을 함께 보존했으며 GPU를 재실행하지 않았다. 이 간격을 장치 유휴 시간 또는 측정 GPU 시간으로 간주하지 않는다.\n\n"
    text+='호스트 래퍼에는 Python·로그 쓰기·스케줄링·네이티브 호출이 함께 포함된다. 긴 메모리 조회 래퍼를 발견했다는 사실이 순수 API 지연이나 GIL·드라이버 원인을 확정하지 않는다. 프로세스 배치는 IPC·인터프리터·스케줄링 등을 함께 바꾼다. 부모 CPU는 독립 reader를 포함하지 않으며, 스레드 방식의 소유 프로세스 CPU에는 다른 부모 스레드가 포함되므로 전체 CPU 절감으로 해석하지 않는다. 한H100·고정 소프트웨어·합성 입력의 기술적 관측이며 독립 표본 CI나 서빙 기본값 권고를 만들지 않는다.\n\n'
    text+='후속 [이슈117](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/117)·[PR118](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/118)은 같은 독립 프로세스에서 실시간 메모리 조회 유무를 비교한다. 메모리 값은 누락을 명시하고 공통 사용률/전력/온도 기준과 기존 전체 메모리 기준을 별도로 유지한다. 이 후속의 CPU 소스 검사는 새 native·GPU 증거가 아니며, 별도 소스/서버 검증과 새 파일럿을 통과한 뒤에만 활성화한다.\n\n'
    text+='[과학적 재구성 보고서](REPORT.md) · [방법·자원·모든 R8·실행 시각](diagnostic-audit/README.md) · [원시 호출/표본 대응](call-context/README.md) · [연결 복구 근거](TRANSPORT_RECONCILIATION.md) · [완전한 오프라인 검증 ZIP](../../output/bundles/process-sampler-diagnostic-complete.zip) · [PR113](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/113)\n'
    (BASE/'OBSERVATIONS.md').write_text(text)
    print(json.dumps(dict(status='pass',units=18,periods=72,R8_bursts=audit['R8_bursts'],valid_points=len(valid),cuda_event_minutes=summary['total_admitted_cuda_event_seconds']/60,max_gap_seconds=max(gaps))))


if __name__=='__main__':main()
