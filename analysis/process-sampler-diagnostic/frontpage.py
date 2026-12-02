"""Publish the fully closed outcome in the portfolio front page and GOAL."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/process-sampler-diagnostic'


def main():
    s=json.loads((BASE/'summary.json').read_bytes());a=json.loads((BASE/'diagnostic-audit/inventory.json').read_bytes())
    if s['dataset_state']!='complete' or s['successful_timing_units']!=18 or s['observed_admitted_periods']!=72:
        raise ValueError('Front page requires complete18/72 result')
    if not (BASE/'OBSERVATIONS.md').is_file() or not (BASE/'figures/FIGURE_MANIFEST.json').is_file():
        raise ValueError('Final observations and figures required')
    figures=json.loads((BASE/'figures/FIGURE_MANIFEST.json').read_bytes())
    if figures.get('visual_qa_completed') is not True:raise ValueError('Inspect final rendered figures before front-page publication')
    b=next(g for g in a['groups'] if g['backend']=='B');d=s['recommendations'][0]
    floor='All18 pairs preserved at least99% of thread throughput on both clocks' if d['all18pairs_both_ratios_at_least_0_99'] else 'The all18-pair99% throughput component was not met on both clocks'
    block=f'''**Latest sampler diagnostic completed18/18 conditions and72periods on identical GPU work.** An independent initialized process still left observation gaps: only **{b['strict_eligible_periods']}/36 process periods** passed the original start/status/gap component, orderly lifecycle and separately added query-end guard. {floor}; all full-output, original-binary and headroom checks passed. The complete operational criterion remains unmet. [Final results and limits](results/process-sampler-diagnostic/OBSERVATIONS.md) · [Every raw period and file-only reconstruction](results/process-sampler-diagnostic/REPORT.md) · [Complete portable ZIP](output/bundles/process-sampler-diagnostic-complete.zip)

![Full sampler-method coverage components](results/process-sampler-diagnostic/figures/method-coverage-components.png)

Both arms use the same original four-packing/reset at2048x4096 BF16,72GiB allocation andR8/B79 work. Raw call/trace correspondence locates long host wrappers without identifying a pure API/GIL/driver cause. Parent CPU omits the independent reader; point resources are not whole-session averages or energy. One failed SSH was recovered from the already-closed original output without GPU replay. [Method/resource/burst inventory](results/process-sampler-diagnostic/diagnostic-audit/README.md) · [Call/trace context](results/process-sampler-diagnostic/call-context/README.md) · [Resume/stop controls](analysis/process-sampler-diagnostic/SESSION.md) · [Next separately registered query-policy study](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/118)

'''
    p=ROOT/'README.md';text=p.read_text();needle='**Latest1024/2048-row follow-up'
    if '**Latest sampler diagnostic completed' in text:raise ValueError('Front-page block already exists; inspect before replacing')
    text=text.replace(needle,block+'**1024/2048-row follow-up',1);p.write_text(text)
    p=ROOT/'GOAL.md';lines=p.read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('| 같은 GPU 작업의 스레드·프로세스 계측 진단 |'):
            lines[index]=f"| 같은 GPU 작업의 스레드·프로세스 계측 진단 | 완료 ·18/18 | 동일4packing·2048행·72GiB·R8/B79로72구간·5,688R8를 수집했다. 전체 출력·바이너리·메모리 여유 검사는 통과했지만 프로세스 엄격 계측 통과는{b['strict_eligible_periods']}/36이어서 전체 권고는 미충족이다. 처리량99% 요소는{'통과' if d['all18pairs_both_ratios_at_least_0_99'] else '미충족'}다. 긴 메모리 조회 호스트 래퍼와 모든 공백·경계 초과를 보존했으며 API/드라이버 원인을 단정하지 않는다. SSH255 한 건은 닫힌 원자료만 읽어 복구했고 재생하지 않았다. 후속 메모리 조회 정책은 별도이슈117·PR118에서 진행한다. [결과·한계](results/process-sampler-diagnostic/OBSERVATIONS.md) · [완전 ZIP](output/bundles/process-sampler-diagnostic-complete.zip) · [PR113](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/113) |"
            break
    else:raise ValueError('Current GOAL row missing')
    p.write_text('\n'.join(lines)+'\n')
    p=ROOT/'experiments/process-sampler-diagnostic/STATUS.md';text=p.read_text().replace('Current stage: held-out collection in progress,18 registered seed/pool units and72 measured periods.','Current stage: complete18/18 held-out seed/pool units and72/72 measured periods. The operational process criterion is unmet; this is a completed negative result.').replace('Complete method-wide distributions and all18 paired throughput ratios remain pending.','All method-wide distributions and18 paired throughput ratios are now available in the complete scientific/auxiliary exports.');p.write_text(text)
    p=ROOT/'.lab/process-sampler-diagnostic/LIVE.json';state=json.loads(p.read_bytes());state.update(execution_state='complete_pending_final_review_and_main_merge',active_session=None,accepted_units_last_seen=18,periods_last_seen=72,completed_utc=datetime.now(timezone.utc).isoformat());p.write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(dict(status='pass',front_page=True,GOAL=True,strict_process_periods=b['strict_eligible_periods'],operational_eligible=d['eligible'])))


if __name__=='__main__':main()
