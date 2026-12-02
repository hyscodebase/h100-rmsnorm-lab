"""Expose the final direct-C comparison after exact figure QA; no GPU work."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/packing-current-c-rows'


def main():
    s=json.loads((BASE/'summary.json').read_bytes())
    if (s['dataset_state']!='complete' or s['successful_timing_units']!=18
            or s['observed_admitted_periods']!=144):
        raise ValueError('Final front page requires18closed units/144periods')
    m=json.loads((BASE/'figures/FIGURE_MANIFEST.json').read_bytes())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if m.get('visual_qa_completed') is not True or m['summary_sha256']!=sha(BASE/'summary.json'):
        raise ValueError('Exact final snapshot figure QA is required')
    for name,digest in m['images_sha256'].items():
        if sha(BASE/'figures'/name)!=digest:raise ValueError('Rendered image changed after QA')
    if not (BASE/'OBSERVATIONS.md').is_file():raise ValueError('Final findings missing')
    rows=list(csv.DictReader((BASE/'primary.csv').open()))
    def changes(size):
        return ' / '.join(f"{statistics.median(100*(float(r['wall_ratio_B_over_A'])-1) for r in rows if int(r['rows'])==size and int(r['pool'])==pool):+.2f}%" for pool in (1,64,1152))
    perf=sum(d['all_six_both_ratios_at_least_1_05'] for d in s['recommendations'])
    eligible=sum(d['eligible'] for d in s['recommendations'])
    block=f'''**Latest direct current-C comparison completed18/18 units and144periods.** The unchanged four-physical implementation B versus qualified current-C A shows median paired wall-throughput changes of **{changes(512)} at512rows**, and **{changes(2048)} at2048rows** (pools1/64/1152; positive means B is faster). The all-six/both-clock5% performance component passes in **{perf}/6groups**; the original full-memory composite preference passes in **{eligible}/6groups**. All full2048output/tail,original-binary,source/graph and headroom checks pass. [Results and limits](results/packing-current-c-rows/OBSERVATIONS.md) · [Raw periods and reconstruction](results/packing-current-c-rows/REPORT.md) · [Complete portable ZIP](output/bundles/packing-current-c-rows-complete.zip)

![All paired512/2048four-versus-current-C conditions](results/packing-current-c-rows/figures/paired-row-size-ratios.png)

Both sizes retain72GiB full storage and the same reset+normalization workload; fresh8401..8406inputs and pilot-frozen384/78R8bursts keep row sizes paired inside each unit. Measured CUDA-event sum: **{s['total_admitted_cuda_event_seconds']/60:.3f}minutes**. Earlier four-versus-two gains are selection evidence, not proof of speedup over current C++. Different cohorts remain separate; no pooled CI, isolated hardware cause, energy or serving-default claim. The PDFs above retain their earlier scope. [Pause/stop/resume](analysis/packing-current-c-rows/SESSION.md)

'''
    p=ROOT/'README.md';text=p.read_text();needle='**Latest paired packing study completed'
    if '**Latest direct current-C comparison completed' in text:raise ValueError('Final block already exists')
    if needle not in text or '26쪽' not in text.splitlines()[2]:raise ValueError('Expected PDF-first and preceding result header missing')
    p.write_text(text.replace(needle,block+needle,1))
    p=ROOT/'GOAL.md';lines=p.read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('| 512·2048행에서 검증된 C++ 기준과4워프 직접 비교 |'):
            lines[i]=f'| 512·2048행에서 검증된 C++ 기준과4워프 직접 비교 | 완료 ·18/18 | 새8401..8406으로144구간·33,264R8를 수집했다.4/C wall변화 중앙값은512행{changes(512)},2048행{changes(2048)}다. 전체 출력·꼬리·원래 바이너리·소스·여유 검사는통과다.5%성능 요소{perf}/6,기존 전체 계측 포함 선호{eligible}/6이며 이전4/2이득과 구분한다. [결과](results/packing-current-c-rows/OBSERVATIONS.md) · [완전 ZIP](output/bundles/packing-current-c-rows-complete.zip) · [PR122](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/122) |'
            break
    else:raise ValueError('Current GOAL row missing')
    p.write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='pass',units=18,periods=144,performance_groups=perf,eligible_groups=eligible)))


if __name__=='__main__':main()
