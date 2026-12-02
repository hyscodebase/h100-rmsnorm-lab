"""Portable evidence snapshot from the last closed scientific export inventory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/packing-current-c-rows'
sha=lambda b:hashlib.sha256(b).hexdigest()


def main():
    summary=json.loads((BASE/'summary.json').read_bytes())
    state=summary['dataset_state'];units=summary['successful_timing_units']
    if units<1:raise ValueError('At least one closed timing unit is required for this snapshot')
    names=set(summary['inputs_sha256'])
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'experiments/packing-current-c-rows').iterdir() if p.is_file() and p.suffix in ('.py','.json','.md') and p.name!='FINAL_REVIEW.md')
    for namespace in ('packing-row-factorial','packing-midpoint','packing-midpoint-continuation','packing-transition','four-physical-c-buffer-pipeline'):
        names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'experiments'/namespace).iterdir() if p.is_file() and p.suffix in ('.py','.json','.md') and p.name!='FINAL_REVIEW.md')
    for namespace in ('packing-row-factorial','packing-midpoint','packing-midpoint-continuation','packing-transition','four-physical-c-buffer-pipeline'):
        names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'results'/namespace).iterdir() if p.is_file())
    for name,digest in summary['inputs_sha256'].items():
        if sha((ROOT/name).read_bytes())!=digest:raise ValueError('Scientific snapshot input changed: '+name)
    # Select canonical/transport files exclusively from the exported inventory:
    # a just-closed live unit can never slip into an older portable snapshot.
    names.update(p.relative_to(ROOT).as_posix() for p in BASE.iterdir() if p.is_file())
    for folder in ('burst-audit','preflight','monitoring','figures','telemetry-audit','lifecycle-audit','across-cohorts'):
        names.update(p.relative_to(ROOT).as_posix() for p in (BASE/folder).rglob('*') if p.is_file())
    names.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.iterdir() if p.is_file())
    entries={}
    for name in sorted(names):
        p=ROOT/name
        if p.is_symlink() or not p.is_file() or Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe evidence path')
        entries[name]=p.read_bytes()
    label='complete' if state=='complete' and units==18 else f'progress-{units}u'
    destination=ROOT/f'output/bundles/packing-current-c-rows-{label}.zip';destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,data in entries.items():
            info=zipfile.ZipInfo(name,(2026,12,2,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    commands=[['experiments/packing-current-c-rows/report.py','--verify'],['analysis/packing-current-c-rows/audit.py','--verify']]
    commands.extend([['experiments/packing-row-factorial/report.py','--verify'],['experiments/four-physical-c-buffer-pipeline/report.py','--verify'],['experiments/packing-transition/report.py','--verify']])
    if state=='complete':
        commands.append(['experiments/packing-current-c-rows/telemetry_audit.py','--verify-output-dir','results/packing-current-c-rows/telemetry-audit'])
        commands.append(['analysis/packing-current-c-rows/lifecycle.py'])
    checks=[]
    with tempfile.TemporaryDirectory(prefix='h100-row-evidence-relocated-') as directory:
        target=Path(directory)
        with zipfile.ZipFile(destination) as z:
            if z.testzip() is not None:raise ValueError('ZIP checksum failed')
            z.extractall(target)
        for command in commands:
            p=subprocess.run([sys.executable,'-B',*command],cwd=target,capture_output=True,text=True,timeout=90)
            if p.returncode:raise ValueError('Relocated verification failed ['+' '.join(command)+']: '+p.stderr)
            checks.append(dict(command='python3 -B '+' '.join(command),stdout=p.stdout,stderr=p.stderr))
        for name,data in entries.items():
            if (target/name).read_bytes()!=data:raise ValueError('Relocated analysis changed retained output: '+name)
    manifest=dict(status='pass',dataset_state=state,closed_timing_units=units,registered_timing_units=18,
        admitted_periods=summary['observed_admitted_periods'],registered_periods=144,
        progress_snapshot=state!='complete',scope='Fresh relocated stdlib scientific/burst plus both selection-parent and preceding-cohort reports, and final sensor/lifecycle verification; no.git/.lab/Git/SSH/GPU/compiler/C ELF or new native execution',
        members=len(entries),zip_bytes=destination.stat().st_size,zip_sha256=sha(destination.read_bytes()),checks=checks,
        packaging_timestamp_only=True,member_sha256={n:sha(v) for n,v in entries.items()})
    destination.with_suffix('.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:manifest[k] for k in ('status','dataset_state','closed_timing_units','admitted_periods','progress_snapshot','members','zip_bytes','zip_sha256')}))


if __name__=='__main__':main()
