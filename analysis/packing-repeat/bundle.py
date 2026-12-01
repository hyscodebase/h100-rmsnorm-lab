"""Final-only deterministic portable archive of original and paired repeat evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import compare


def main():
    paired=compare.analyze(ROOT)
    if paired['state']!='complete' or paired['matched_closed_units']!=18:
        raise ValueError('Portable final bundle requires all18 matched closed repeats')
    paths=set(paired['input_sha256'])
    for namespace in ('four-two-packing-pipeline','packing-exact-repeat'):
        base=ROOT/'results'/namespace
        summary=json.loads((base/'summary.json').read_bytes())
        if summary['dataset_state']!='complete' or summary['successful_timing_units']!=18:
            raise ValueError('Both cohorts must be completely audited')
        paths.update(summary['inputs_sha256'])
        paths.update(p.relative_to(ROOT).as_posix() for p in base.rglob('*') if p.is_file())
    for folder in ('analysis/packing-repeat','experiments/packing-exact-repeat'):
        paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).iterdir() if p.is_file())
    paths.update(('README.md','GOAL.md'))
    entries={}
    for name in sorted(paths):
        p=ROOT/name
        if p.is_symlink() or not p.is_file() or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('Unsafe or missing evidence member: '+name)
        entries[name]=p.read_bytes()
    destination=ROOT/'output/bundles/packing-exact-repeat-reproduction.zip'
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,raw in entries.items():
            info=zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            archive.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    checks=[]
    commands=[['experiments/four-two-packing-pipeline/report.py','--verify'],
        ['experiments/four-two-packing-pipeline/report.py','--results','results/packing-exact-repeat','--verify'],
        ['analysis/packing-repeat/compare.py','--verify']]
    with tempfile.TemporaryDirectory(prefix='h100-paired-repeat-portable-') as directory:
        target=Path(directory)
        with zipfile.ZipFile(destination) as archive:
            if archive.testzip() is not None:raise ValueError('ZIP checksum error')
            archive.extractall(target)
        if (target/'.git').exists() or (target/'.lab').exists():raise ValueError('Private checkout state in bundle')
        for command in commands:
            result=subprocess.run([sys.executable,'-B',*command],cwd=target,capture_output=True,text=True,timeout=90)
            if result.returncode:raise ValueError('Fresh relocated verification failed: '+result.stderr)
            checks.append(dict(command='python3 -B '+' '.join(command),stdout=result.stdout,stderr=result.stderr))
    sha=lambda raw:hashlib.sha256(raw).hexdigest()
    manifest=dict(status='pass',scope='Fresh relocated stdlib-only verification of original scientific cohort, separate repeat and paired comparison; no Git/SSH/GPU/native re-execution',
        members=len(entries),zip_sha256=sha(destination.read_bytes()),zip_bytes=destination.stat().st_size,
        original_pilot_reused=True,independent_seed_count_not_doubled=True,checks=checks,
        timestamp_scope='Fixed packaging timestamps only; original observed timestamps retained in raw records',
        member_sha256={name:sha(raw) for name,raw in entries.items()})
    destination.with_suffix('.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:manifest[k] for k in ('status','members','zip_sha256','zip_bytes')}))


if __name__=='__main__':main()
