"""Final-only descriptive findings for the direct qualified-C baseline."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/packing-current-c-rows'
sys.path.insert(0,str(ROOT/'experiments/packing-current-c-rows'))
import report


def main():
    s,exports=report.build(root=ROOT)
    if (s['dataset_state']!='complete' or s['successful_timing_units']!=18
            or s['observed_admitted_periods']!=144):
        raise ValueError('Final findings require18closed units/144periods')
    for name,raw in exports.items():
        if (BASE/name).read_bytes()!=raw:raise ValueError('Scientific export differs: '+name)
    for command in (['analysis/packing-current-c-rows/audit.py','--verify'],
            ['experiments/packing-current-c-rows/telemetry_audit.py','--verify-output-dir','results/packing-current-c-rows/telemetry-audit']):
        subprocess.run([sys.executable,'-B',*command],cwd=ROOT,check=True,capture_output=True)
    m=json.loads((BASE/'figures/FIGURE_MANIFEST.json').read_bytes())
    if m.get('visual_qa_completed') is not True or m['summary_sha256']!=hashlib.sha256(exports['summary.json']).hexdigest():
        raise ValueError('Inspect final figures for this exact snapshot first')
    for name,digest in m['images_sha256'].items():
        if hashlib.sha256((BASE/'figures'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Figure changed after QA')
    primary=list(csv.DictReader(io.StringIO(exports['primary.csv'].decode())))
    sensor=json.loads((BASE/'telemetry-audit/AUDIT.json').read_bytes())
    group=next(g for g in sensor['groups'] if g['group']=='all')
    bursts=json.loads((BASE/'burst-audit/inventory.json').read_bytes())['bursts']
    if bursts!=18*4*(384+78):raise ValueError('Frozen burst inventory differs')
    points=list(csv.DictReader(io.StringIO(exports['nvml.csv'].decode())))
    valid=[r for r in points if r['status']=='valid']
    util=[float(r['utilization_percent']) for r in valid if r['utilization_percent']!='']
    memory=[float(r['memory_used_bytes']) for r in valid if r['memory_used_bytes']!='']
    yes=lambda x:'통과' if x else '미충족'
    text='# 512/2048행: 검증된 C++ 기준과 기존4워프 구현의 직접 비교\n\n'
    text+='새8401..8406×풀1/64/1152의 **18단위·144구간**을 모두 수집했다. **A=검증된 고정 리비전의 검증된 vLLM C++,B=기존4물리 워프 Triton**이다. 동일한 C++ 연산자가 측정 밖의 정확도 기준이기도 하며, 실제 측정 역할·ELF·정규화 바이너리·소스·그래프·별칭을 검사했다.72GiB 전체 저장을 유지하면서512행 접두부와2048행을 같은 단위에서 비교했다. 구간 전후 두 구현의 전체2048행 출력 및512행 뒤쪽 보존,4GiB여유 검사가 포함된다. 작업은reset+정규화이며 서빙 전체가 아니다.\n\n'
    text+='| 행 | 풀 | 짝지은 입력 |4/C wall 변화 중앙값 [최소,최대] % | CUDA 변화 중앙값 [최소,최대] % | 모든6입력·두 시계5% 성능 요소 | 기존 전체 계측 | 등록한 복합 작업 선호 |\n| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |\n'
    for size in (512,2048):
        for pool in (1,64,1152):
            selected=[r for r in primary if int(r['rows'])==size and int(r['pool'])==pool]
            d=next(r for r in s['recommendations'] if r['rows']==size and r['pool']==pool)
            def fmt(clock):
                v=[100*(float(r[clock+'_ratio_B_over_A'])-1) for r in selected]
                return f'{statistics.median(v):+.3f} [{min(v):+.3f},{max(v):+.3f}]'
            text+=f"| {size} | {pool} | {len(selected)}/6 | {fmt('wall')} | {fmt('cuda')} | {yes(d['all_six_both_ratios_at_least_1_05'])} | {yes(d['complete_telemetry'])} | {yes(d['eligible'])} |\n"
    text+='\n양의 변화는4워프가 C++보다 빠르다는 뜻이고, 음의 변화는 느리다는 뜻이다. 판정은 원래 보고서의 등록된 불리언을 그대로 사용한다. 성능 요소는 같은 크기·풀의 모든6입력·두 시계에서4/C>=1.05를 요구한다. 등록된 작업 내 선호에는 정확도·메모리 여유·전체 계측도 필요하다. 느린/초기 묶음·계측 공백을 제외하지 않고 누락을0이나 이전 값으로 채우지 않았다.\n\n'
    text+='![모든 짝지은4/C비율](figures/paired-row-size-ratios.png)\n\n![같은 단위 안의 크기 대비](figures/within-unit-row-size-interaction.png)\n\n'
    text+=f"측정 CUDA 이벤트 합 **{s['total_admitted_cuda_event_seconds']/60:.3f}분**, 구간 wall합 **{s['total_admitted_period_wall_seconds']/60:.3f}분**이며 **{bursts:,}R8묶음**을 원형 보존했다. 유효 자원 포인트 **{len(valid):,}개**의 사용률 중앙값 **{statistics.median(util):g}%**, 실제 메모리 관측 최대 **{max(memory)/(1<<30):.3f}GiB**다. 이는 전체 세션 시간 가중 사용률·에너지·독립 표본 수가 아니다. 내부 시작 공백>1.5초 **{group['internal_gaps_over_1_5_seconds']}건**, 조회 종료 경계 초과 **{group['query_end_after_period_end_count']}건**을 보존했다.\n\n"
    text+='실제8400파일럿의12조건×5R8샘플을 먼저 공개한 뒤 원래30초최소이벤트/90초최대wall 투영 규칙으로512행384R8·2048행78R8를 고정했다. 이 투영은 실제 구간 길이를 보장하지 않는다. 원래4워프 정규화 및2048reset을 유지했고,512reset은 실제 파일럿에서8워프·18레지스터·0스필과 비트 복사를 검증했다. 소스13개·타이밍 핀·native checkout은 본 실험 전체에서 고정했다.\n\n'
    text+='512행은 완료된4/2패킹 자료의 성능 요소를 보고 선택했다. 그 자료에서의 상대 개선은 현재 C++ 대비 개선을 증명하지 않는다. 이번 직접 비교는 별도 새 입력/수집 기간이며, 선택 자료와 합친 독립 반복·신뢰구간으로 취급하지 않는다. 한H100·고정 스택·합성reset+norm의 기술적 결과다. 행 수가 그리드·reset작업·활성 바이트를 함께 바꾸므로 고립된 워프/레지스터/캐시/HBM 원인,보편적 전이점,CPU절감,에너지 이득 또는 서빙 기본값을 주장하지 않는다.\n\n'
    text+='[과학적 보고서·원자료](REPORT.md) · [모든R8시각](burst-audit/README.md) · [계측 값·공백·경계](telemetry-audit/AUDIT.md) · [수명주기](lifecycle-audit/README.md) · [재현 ZIP](../../output/bundles/packing-current-c-rows-complete.zip) · [중단·재개](../../analysis/packing-current-c-rows/SESSION.md) · [PR122](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/122)\n'
    (BASE/'OBSERVATIONS.md').write_text(text)
    print(json.dumps(dict(status='pass',units=18,periods=144,valid_resource_points=len(valid))))


if __name__=='__main__':main()
