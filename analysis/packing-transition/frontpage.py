"""Expose final verified packing results while preserving the PDF-first header."""
import csv,hashlib,io,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/packing-transition'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
def main():
    s=json.loads((BASE/'summary.json').read_bytes())
    if s['dataset_state']!='complete' or s['successful_timing_units']!=18 or s['observed_admitted_periods']!=144:raise ValueError('Final front page requires18closed units/144periods')
    m=json.loads((BASE/'figures/FIGURE_MANIFEST.json').read_bytes())
    if m.get('visual_qa_completed') is not True or m['summary_sha256']!=sha((BASE/'summary.json').read_bytes()):raise ValueError('Final figure QA for this exact snapshot is required')
    for name,digest in m['images_sha256'].items():
        if sha((BASE/'figures'/name).read_bytes())!=digest:raise ValueError('Rendered figure changed after QA')
    if not (BASE/'OBSERVATIONS.md').is_file():raise ValueError('Final findings are missing')
    rows=list(csv.DictReader((BASE/'primary.csv').open()))
    def gains(size):
        return ' / '.join(f"{statistics.median(100*(1/float(r['wall_ratio_B_over_A'])-1) for r in rows if int(r['rows'])==size and int(r['pool'])==pool):.2f}%" for pool in (1,64,1152))
    eligible=sum(d['eligible'] for d in s['recommendations'])
    block=f'''**Latest paired packing study completed18/18 units and144periods.** With the same72GiB full storage, four-physical versus two-physical variants show median per-input wall-throughput gains of **{gains(768)} at768rows**, versus **{gains(2048)} at2048rows** (pools1/64/1152). All full2048-row output/tail,original-binary,source/graph and headroom checks pass. The registered complete criterion is eligible in **{eligible}/6 size/pool groups**; performance components and full-memory telemetry remain separate. [Results and limits](results/packing-transition/OBSERVATIONS.md) · [Every period and raw reconstruction](results/packing-transition/REPORT.md) · [Complete portable ZIP](output/bundles/packing-transition-complete.zip)

![All paired768/2048packing conditions](results/packing-transition/figures/paired-row-size-ratios.png)

Fresh8301..8306inputs, fixed284/79R8bursts per768/2048period, and the same original implementations keep the two sizes paired inside each unit. Measured CUDA-event sum: **{s['total_admitted_cuda_event_seconds']/60:.3f}minutes**. Different earlier512/1024cohort seeds and episodes stay separate in the [three-cohort descriptive comparison](results/packing-transition/across-cohorts/README.md). No pooled inference, universal dispatch boundary, isolated hardware cause, energy or serving-default claim. The PDFs above keep their earlier scope; this cohort is in the linked reports/ZIP. [Pause/stop/resume](analysis/packing-transition/SESSION.md)

'''
    p=ROOT/'README.md';text=p.read_text();needle='**Latest query-policy study completed'
    if '**Latest paired packing study completed' in text:raise ValueError('Final block already present')
    if needle not in text or '26쪽' not in text.splitlines()[2]:raise ValueError('Expected PDF-first header/preceding result missing')
    p.write_text(text.replace(needle,block+needle,1))
    p=ROOT/'GOAL.md';lines=p.read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('|512·1024행 사이의768행 패킹 비교 |'):
            lines[index]=f'| 512·1024행 사이의768행 패킹 비교 | 완료 ·18/18 | 새8301..8306으로144구간·26,136R8를 수집했다.4/2구현 wall이득 중앙값은768행{gains(768)},2048행{gains(2048)}다. 전체 출력·꼬리·원래 바이너리·소스·메모리 여유가 통과했고 기존 전체 채택 기준 통과 그룹은{eligible}/6이다. 성능 요소와 계측을 구분하고 이전512/1024자료를 독립 반복으로 합치지 않는다. [결과](results/packing-transition/OBSERVATIONS.md) · [완전 ZIP](output/bundles/packing-transition-complete.zip) · [PR120](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/120) |'
            break
    else:raise ValueError('Current GOAL row missing')
    p.write_text('\n'.join(lines)+'\n');print(json.dumps(dict(status='pass',units=18,periods=144,eligible_groups=eligible)))
if __name__=='__main__':main()
