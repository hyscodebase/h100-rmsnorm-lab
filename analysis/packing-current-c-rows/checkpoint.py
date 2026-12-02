"""Publish closed evidence only; no GPU or native checkout operation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
NS='experiments/packing-current-c-rows'
BASE=ROOT/'results/packing-current-c-rows'
sys.path.insert(0,str(ROOT/NS))
import protocol as k


def run(*args):
    return subprocess.run(list(args),cwd=ROOT,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--push',action='store_true');a=p.parse_args()
    pin=k.pipeline_pin_identity(k.load_plan(),BASE/'PIPELINE_PIN.json')
    if pin['pipeline_pin_sha256']!='28c4e464440e1859f95d519bb9a91ba73339bfc5e2b262383227bec83f11cd5d':
        raise ValueError('Registered source pin differs')
    if k.sha((BASE/'TIMING_PIN.json').read_bytes())!='a4d7e205f2e7f698b5758f723d3291babcd8ae4f4a3d21ae2baf10cdaaeb8e98':
        raise ValueError('Registered timing pin differs')
    run(sys.executable,'-B','analysis/packing-current-c-rows/publish.py','--stage','timing')
    run(sys.executable,'-B','analysis/packing-current-c-rows/audit.py')
    run(sys.executable,'-B',NS+'/telemetry_audit.py','--output-dir','results/packing-current-c-rows/telemetry-audit')
    s=json.loads((BASE/'summary.json').read_bytes())
    b=json.loads((BASE/'burst-audit/inventory.json').read_bytes())
    sensor=json.loads((BASE/'telemetry-audit/AUDIT.json').read_bytes())
    g=next(x for x in sensor['groups'] if x['group']=='all')
    n=s['successful_timing_units'];periods=s['observed_admitted_periods']
    text=f'''# Paired current-C timing snapshot

State:{s['dataset_state']}; **{n}/18accepted units,{periods}/144periods**. A=qualified current C++,B=unchanged original four-physical candidate. All scientific exports reproduce from authenticated closed transport; all{b['bursts']}R8bursts remain. Event sum:{s['total_admitted_cuda_event_seconds']/60:.3f}min; period wall:{s['total_admitted_period_wall_seconds']/60:.3f}min. Sensor starts:{g['sample_count']}; internal gaps>1.5s:{g['internal_gaps_over_1_5_seconds']}; query-end overruns:{g['query_end_after_period_end_count']}. These are measured-period observations, not whole-session/time-weighted utilization or energy.

Source13controls9654fe158dfa7599532bbefebdd3bdd5096d3914/PIPELINE_PIN28c4e464440e1859f95d519bb9a91ba73339bfc5e2b262383227bec83f11cd5d and native82cab157490e64069eab3cf0f3d5d1baf1bbd888 remain frozen through all18fresh8401..8406×3pool units. TIMING_PINa4d7e205f2e7f698b5758f723d3291babcd8ae4f4a3d21ae2baf10cdaaeb8e98 fixes384/78R8at512/2048rows from published8400pilot1820ce4. Original full-memory telemetry and direct4/C>=1.05both-clock/all-six rules remain separate from performance components. No partial final judgment or serving/default claim.

69local Mac and actual69Linux CPU/source/build checks precede pilot; actual native/Mac timing proofs match. Sevenauxiliary corruption/missing-field/owned-stop CPU checks pass, not actual GPU-stop proof. Local setup rejections remain under preflight; no failed GPU replay. Implementing-root reviews and CPU checks are not independent human review or GitHub CI. [Pause/stop/resume](../../analysis/packing-current-c-rows/SESSION.md).
'''
    (ROOT/NS/'STATUS.md').write_text(text)
    goal=ROOT/'GOAL.md';lines=goal.read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('| 512·2048행에서 검증된 C++ 기준과4워프 직접 비교 |'):
            label='수집 완료' if n==18 else '수집 중'
            lines[index]=(f'| 512·2048행에서 검증된 C++ 기준과4워프 직접 비교 | {label} · {n}/18 | '
                f'새 입력 8401..8406에서 {periods}/144구간·{b["bursts"]:,} R8를 저장·검증했다. '
                f'측정 CUDA 이벤트 합 {s["total_admitted_cuda_event_seconds"]/60:.3f}분. '
                'A=검증된 고정 C++, B=기존4워프이며 소스13개·실행량384/78·native를 유지한다. '
                '최종 판정은 전체 수집·감사 뒤에 작성한다. '
                '[실측 상태](experiments/packing-current-c-rows/STATUS.md) · '
                '[원자료](results/packing-current-c-rows/REPORT.md) · '
                '[PR122](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/122) |')
            break
    else:raise ValueError('Current experiment GOAL row missing')
    goal.write_text('\n'.join(lines)+'\n')
    if a.push:
        run(sys.executable,'-B','analysis/packing-current-c-rows/stage_snapshot.py')
        run('git','add',NS+'/STATUS.md','GOAL.md')
        run('git','diff','--cached','--check','--','.',':!**/*.svg')
        changed=subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode
        if changed==1:
            run('git','commit','-q','-m',f'Record {n} closed paired current C units with raw evidence')
            run('git','push','-q','origin','HEAD')
        elif changed!=0:raise ValueError('Cannot inspect staged state')
    print(json.dumps(dict(status='pass',closed_units=n,periods=periods,R8_bursts=b['bursts'],pushed=a.push)))


if __name__=='__main__':main()
