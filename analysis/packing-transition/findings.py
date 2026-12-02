"""Final-only Korean findings; no runtime source/criterion mutation."""
import csv,hashlib,io,json,statistics,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/packing-transition'
sys.path.insert(0,str(ROOT/'experiments/packing-transition'));import report

def main():
    s,exports=report.build(root=ROOT)
    if s['dataset_state']!='complete' or s['successful_timing_units']!=18 or s['observed_admitted_periods']!=144:raise ValueError('Final findings require18closed units/144periods')
    for name,raw in exports.items():
        if (BASE/name).read_bytes()!=raw:raise ValueError('Scientific export differs: '+name)
    for command in (['analysis/packing-transition/audit.py','--verify'],['experiments/packing-transition/telemetry_audit.py','--verify-output-dir','results/packing-transition/telemetry-audit']):
        subprocess.run([sys.executable,'-B',*command],cwd=ROOT,check=True,capture_output=True)
    f=json.loads((BASE/'figures/FIGURE_MANIFEST.json').read_bytes())
    if f.get('visual_qa_completed') is not True:raise ValueError('Inspect final ratio/interaction figures first')
    primary=list(csv.DictReader(io.StringIO(exports['primary.csv'].decode())))
    sensor=json.loads((BASE/'telemetry-audit/AUDIT.json').read_bytes());all_sensor=next(g for g in sensor['groups'] if g['group']=='all')
    bursts=json.loads((BASE/'burst-audit/inventory.json').read_bytes())['bursts']
    if bursts!=18*4*sum(s['calibration']['replay_bursts_by_rows'].values()):raise ValueError('Frozen R8 inventory differs')
    points=list(csv.DictReader(io.StringIO(exports['nvml.csv'].decode())));valid=[p for p in points if p['status']=='valid']
    util=[float(p['utilization_percent']) for p in valid if p['utilization_percent']!=''];memory=[float(p['memory_used_bytes']) for p in valid if p['memory_used_bytes']!='']
    yes=lambda value:'통과' if value else '미충족'
    text='#768/2048행의 원래4·2물리 워프 구현 비교\n\n'
    text+='새8301..8306입력×풀1/64/1152의 **18/18단위·144/144구간**을 모두 수집했다. A=기존4물리 워프 구현,B=기존2물리 워프 구현이며, 현재 C++는 측정 밖의 정확도 기준이다.72GiB 전체 저장과 동일한 원래 커널 바이너리를 유지하며768행과2048행을 같은 단위에서 비교한다. 각 구간 전후에는 두 구현의 전체2048행 출력과768행 뒤쪽의 보존까지 검사했다. 비교 대상은reset+정규화 복합 작업이다.\n\n'
    text+='| 행 | 풀 | 짝지은 입력 |4/2 wall 이득 중앙값 [최소,최대] % | CUDA 이득 중앙값 [최소,최대] % |4구현의 일관된5% 성능 요소 | 기존 전체 계측 | 등록한 복합 작업 선호 기준 |\n| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |\n'
    for size in (768,2048):
        for pool in (1,64,1152):
            selected=[r for r in primary if int(r['rows'])==size and int(r['pool'])==pool]
            d=next(r for r in s['recommendations'] if r['rows']==size and r['pool']==pool)
            def fmt(clock):
                values=[100*(1/float(r[clock+'_ratio_B_over_A'])-1) for r in selected]
                return f'{statistics.median(values):.3f} [{min(values):.3f},{max(values):.3f}]'
            text+=f"| {size} | {pool} | {len(selected)}/6 | {fmt('wall')} | {fmt('cuda')} | {yes(d['all_six_reciprocal_ratios_at_least_1_05'])} | {yes(d['complete_telemetry'])} | {yes(d['eligible'])} |\n"
    text+='\n판정은 기존 보고서의 사전 등록된 불리언 값을 그대로 가져왔다. 일관된5%는 같은 크기·풀에서 모든6입력·두 시계에 적용하며, 등록된 작업 내 선호에는 정확도·메모리 여유·전체 계측도 필요하다. 초깃값·느린 묶음·계측 공백을 제외하지 않았고 기준이나 고정 작업량을 바꾸지 않았다.\n\n'
    text+='![모든 입력의 짝지은 비율](figures/paired-row-size-ratios.png)\n\n![같은 단위 안의 행 수 대비](figures/within-unit-row-size-interaction.png)\n\n'
    text+=f"측정 CUDA 이벤트 합은 **{s['total_admitted_cuda_event_seconds']/60:.3f}분**,wall합은 **{s['total_admitted_period_wall_seconds']/60:.3f}분**이다. 고정284/79R8를 적용한 **{bursts:,}R8묶음**을 보존했다. 유효 자원 표본 **{len(valid):,}개**의 사용률 포인트 중앙값은 **{statistics.median(util):g}%**, 실제 메모리 관측 최대는 **{max(memory)/(1<<30):.3f}GiB**다. 이는 전체 세션의 시간 가중 사용률·에너지 또는 독립 표본 수가 아니다.\n\n"
    text+=f"계측 내부 시작 공백>1.5초 관측 **{all_sensor['internal_gaps_over_1_5_seconds']}건**,조회 종료의 측정 경계 초과 **{all_sensor['query_end_after_period_end_count']}건**을 원형 보존했다. 자원 값은 유한한 실제 관측만 요약하고 누락을0이나 이전 값으로 채우지 않았다. 호출 래퍼와wall−event차에는 서로 다른 시계·Python·스케줄링·기록·호출이 섞여 있으므로 API/GIL/드라이버 원인이나 CPU절감을 분리해 증명하지 않는다.\n\n"
    text+='원래 SSH255한 건은 public supervisor가8구간을 정상 종료한 뒤 발생했다. 원래 실패 영수증·요청·SSH바이트와 read-only다운로드 명령·시각·원자료 해시를 보존하고 동일한 닫힌 기록만 회수했다. GPU를 재실행하지 않았으며 다음 미완료 조건부터 이어갔다.\n\n'
    text+='원래 두 정규화PTX/cubin과2048reset을 유지하고, 새768reset은 실제8300파일럿에서8워프·18레지스터·0스필과 비트 복사를 검증했다.12조건×5R8원자료를 먼저 공개한 뒤 크기별 실행량284/79를 고정했다. 파일럿의30~90초 투영은 실제 구간의 보장된 경계가 아니다. 한 단위는 두 크기의4구간씩이며 모든 구간의 전체2048행 검증·소스/포인터/별칭·그래프·4GiB여유를 검사했다.\n\n'
    text+='768행은 완료한512/2048및1024/2048자료를 보고 고른 후속 크기다. 연구 전체가 처음부터 사전 등록됐다고 주장하지 않는다. 별도 입력·수집 기간인 세 자료를 합친 독립 반복이나 신뢰구간으로 취급하지 않으며,2048행 내부 기준은 각 자료 안에서 유지한다. 행 수가그리드·reset작업·활성 바이트를 함께 바꾸므로 단일 워프/레지스터/캐시/HBM인과나 보편적 전이점·서빙 기본값·에너지 이득을 주장하지 않는다. 한H100·고정 소프트웨어·합성 작업의 기술적 결과다.\n\n'
    text+='[세 자료의 구분된 비교표](across-cohorts/README.md) · [과학적 보고서와 원자료](REPORT.md) · [모든 R8시각](burst-audit/README.md) · [계측 값·공백·경계](telemetry-audit/AUDIT.md) · [실행 수명주기](lifecycle-audit/README.md) · [완전 파일 기반 재현 ZIP](../../output/bundles/packing-transition-complete.zip) · [중단·재개](../../analysis/packing-transition/SESSION.md) · [PR120](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/120)\n'
    (BASE/'OBSERVATIONS.md').write_text(text)
    print(json.dumps(dict(status='pass',units=18,periods=144,valid_resource_points=len(valid))))

if __name__=='__main__':main()
