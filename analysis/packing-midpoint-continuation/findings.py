"""Final Korean observations from the complete audited resumed cohort only."""
import csv,hashlib,io,json,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/packing-midpoint-continuation'
sys.path.insert(0,str(ROOT/'experiments/packing-midpoint-continuation'));import report
sha=lambda data:hashlib.sha256(data).hexdigest()

def main():
    summary,exports=report.build(root=ROOT)
    if (summary['dataset_state'],summary['successful_timing_units'],summary['observed_admitted_periods'])!=('complete',18,144):
        raise ValueError('Final observations require the complete18/144 resumed cohort')
    for name,raw in exports.items():
        if (BASE/name).read_bytes()!=raw:raise ValueError('Scientific exports differ: '+name)
    def rows(name):return list(csv.DictReader(io.StringIO(exports[name].decode())))
    primary,interactions=rows('primary.csv'),rows('interaction.csv');sensor=json.loads((BASE/'telemetry-audit/AUDIT.json').read_bytes());all_sensor=sensor['groups'][0]
    if sensor['dataset_state']!='complete' or sensor['observed_periods']!=144:raise ValueError('Final sensor audit required')
    items=[]
    for size in (1024,2048):
        for pool in (1,64,1152):
            selected=[r for r in primary if int(r['rows'])==size and int(r['pool'])==pool]
            if len(selected)!=6 or any(r['complete']!='True' for r in selected):raise ValueError('Complete six seed group missing')
            metrics={}
            for clock in ('wall','cuda'):
                gains=[100*(1/float(r[clock+'_ratio_B_over_A'])-1) for r in selected]
                metrics.update({clock+'_four_gain_percent_median':statistics.median(gains),clock+'_four_gain_percent_min':min(gains),clock+'_four_gain_percent_max':max(gains)})
            preference=next(r for r in summary['recommendations'] if r['rows']==size and r['pool']==pool)
            items.append(dict(rows=size,pool=pool,**metrics,all6_both_clocks_four_gain_at_least5=preference['all_six_reciprocal_ratios_at_least_1_05'],complete_telemetry=preference['complete_telemetry'],eligible=preference['eligible']))
    contrast=[]
    for pool in (1,64,1152):
        selected=[r for r in interactions if int(r['pool'])==pool]
        contrast.append(dict(pool=pool,wall_interaction_change_percent_median=statistics.median(100*(float(r['wall_ratio_small_over_large'])-1) for r in selected),cuda_interaction_change_percent_median=statistics.median(100*(float(r['cuda_ratio_small_over_large'])-1) for r in selected),all6_both_interactions_below1=all(float(r[c+'_ratio_small_over_large'])<1 for r in selected for c in ('wall','cuda'))))
    records=[json.loads((ROOT/name).read_bytes()) for name in summary['inputs_sha256'] if name.startswith(('results/packing-midpoint/collected/timing/records/','results/packing-midpoint-continuation/collected/timing/records/')) and name.endswith('.json')]
    if len(records)!=18:raise ValueError('Wrong admitted record set')
    period_count=0;incomplete=0
    for record in records:
        for period in record['periods']:
            period_count+=1
            incomplete+=not report.telemetry_complete(period['telemetry'],period['period_start_monotonic_seconds'],period['period_end_monotonic_seconds'])
    points=[row for row in rows('nvml.csv') if row['status']=='valid']
    def values(name):return [float(row[name]) for row in points if row.get(name) not in (None,'') and math.isfinite(float(row[name]))]
    utilization=values('utilization_percent');memory=values('memory_used_bytes')
    findings=dict(scope='Complete matched synthetic cohort, resumed across two dates; root-agent analysis, not independent review or a causal/serving claim',groups=items,interactions=contrast,
        admitted_units=18,admitted_periods=period_count,cancelled_checkpoint_periods=6,cancelled_periods_admitted=0,
        measured_cuda_event_seconds=summary['total_admitted_cuda_event_seconds'],measured_period_wall_seconds=summary['total_admitted_period_wall_seconds'],
        valid_point_samples=len(points),utilization_point_median=statistics.median(utilization),peak_point_memory_bytes=int(max(memory)),
        incomplete_periods=incomplete,internal_gaps_over1_5seconds=all_sensor['internal_gaps_over_1_5_seconds'],query_end_overruns=all_sensor['query_end_after_period_end_count'],
        maximum_query_envelope_seconds=all_sensor['query_envelope_seconds']['maximum'],calling_thread_cpu_over_wall=all_sensor['calling_thread_cpu_over_wall'],process_cpu_over_wall=all_sensor['process_cpu_over_wall'],
        summary_sha256=sha((BASE/'summary.json').read_bytes()),sensor_audit_sha256=sha((BASE/'telemetry-audit/AUDIT.json').read_bytes()),analysis_sha256=sha(Path(__file__).read_bytes()))
    prose='# 1024·2048행 패킹 비교: 사용자 중단 후 재개한 전체 결과\n\n'
    prose+='18개 완결 단위·144개 측정 구간의 전체2048행 출력,1024행 뒤쪽 보존,입력/포인터 불변성,원래4·2packing 및 reset 바이너리와 메모리 여유 검사를 통과했다.12월1일11단위와12월2일7단위를 합친 재개 코호트다.중단 당시6개 체크포인트 구간은 별도 원자료로 남기고 주 결과에는 합산하지 않았다.이는 중단 없는 실행이나 날짜 간 독립 재현성 검사가 아니다.\n\n'
    prose+='표는 각 시드의4/2처리량 이득을 먼저 계산한 뒤6시드 중앙값을 취한다.괄호는 관측 최솟값~최댓값이며 신뢰구간이 아니다.같은 실행의 두 행 크기는72GiB 할당을 공유하되 활성 바이트·grid·reset 작업량이 함께 바뀐다.\n\n'
    prose+='| 행 | 풀 | 4packing wall 이득 중앙값(%) [최소,최대] | CUDA-event 이득 중앙값(%) | 모든6시드·두 시계의5% 성능 요소 | 완전 계측 | 전체 채택 |\n|---:|---:|---:|---:|---|---|---|\n'
    for row in items:
        prose+=f"| {row['rows']} | {row['pool']} | {row['wall_four_gain_percent_median']:.3f} [{row['wall_four_gain_percent_min']:.3f},{row['wall_four_gain_percent_max']:.3f}] | {row['cuda_four_gain_percent_median']:.3f} | {row['all6_both_clocks_four_gain_at_least5']} | {row['complete_telemetry']} | {row['eligible']} |\n"
    prose+='\n행 크기 상호작용은 각 단위의(B/A1024)/(B/A2048)로 계산했다.풀별 wall 상호작용 중앙값 변화는'+', '.join(f"{r['pool']}:{r['wall_interaction_change_percent_median']:.3f}%" for r in contrast)+'다.전체 시드별 값은interaction.csv에 남겼다.512/2048의 앞선 코호트는 별도 입력과 수집 일정이므로 그512행 이득과 이번1024행 이득을 동일 실행의 인과 대조로 합치지 않는다.\n\n'
    prose+=f"완결 측정의 CUDA-event 합계는{findings['measured_cuda_event_seconds']/60:.3f}분이고,장치 사용률 유효 포인트{len(points):,}개의 중앙값은{findings['utilization_point_median']:.1f}%,최대 VRAM 관측값은{findings['peak_point_memory_bytes']/(1<<30):.3f}GiB다.이 값들은 측정 구간의 포인트 통계이며 전체 세션 시간 가중 사용률이나 에너지가 아니다.\n\n"
    prose+=f"{period_count}구간 중{incomplete}구간의 기존 계측 완전성 조건이 미충족이다.내부1.5초 초과 공백은{findings['internal_gaps_over1_5seconds']}개,구간 끝을 넘긴 조회는{findings['query_end_overruns']}개이고 최대 호스트 조회 envelope는{findings['maximum_query_envelope_seconds']:.6f}초다.표본을 보간하거나 느린 burst를 제외하지 않았고,성능 요소 통과와 전체 채택을 구분한다.호스트 envelope만으로 NVML/GIL/드라이버 지연의 원인을 분리할 수 없다.\n\n"
    prose+='원래15개 제어 파일과202/79묶음은 재개 중 바꾸지 않았다.재개 제어7파일은 별도로 고정했다.원본11단위,재개7단위,중단6구간,원시 burst·센서·수명주기,오류 및 소스 핀을 함께 보존한다.보고서·검증은 working root agent가 수행했으며 독립 인적 리뷰나 CI 통과를 뜻하지 않는다.다음 진단은 같은4packing GPU 작업에서 준비된 스레드/프로세스 센서 방법을 비교하며,실제 서버 검증과 새 파일럿 이전에는 실행하지 않는다.\n'
    (BASE/'FINDINGS.json').write_text(json.dumps(findings,indent=2,sort_keys=True)+'\n');(BASE/'OBSERVATIONS.md').write_text(prose)
    print(json.dumps(findings))

if __name__=='__main__':main()
