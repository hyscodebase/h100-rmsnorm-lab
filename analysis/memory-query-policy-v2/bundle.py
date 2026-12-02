"""Portable diagnostic snapshot including native failure and recovered transport."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
PREFIX='results/memory-query-policy-v2'
BASE=ROOT/PREFIX
sha=lambda raw:hashlib.sha256(raw).hexdigest()


def main():
    snapshot=json.loads((BASE/'summary.json').read_bytes())
    units=snapshot['successful_timing_units']
    if units<1:raise ValueError('At least one admitted timing unit required')
    names=set(snapshot['inputs_sha256'])
    # The old V1 closed unit remains unadmitted. Include its original source,
    # transport and review-required export so the schema failure is inspectable.
    oldbase=ROOT/'results/memory-query-policy'
    old=json.loads((oldbase/'summary.json').read_bytes())
    names.update(old['inputs_sha256'])
    names.update(p.relative_to(ROOT).as_posix() for p in oldbase.iterdir() if p.is_file())
    names.update(p.relative_to(ROOT).as_posix() for p in (oldbase/'transport/timing').rglob('*') if p.is_file())
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'experiments/memory-query-policy').iterdir() if p.is_file() and p.suffix in ('.py','.json','.md'))
    for name,digest in snapshot['inputs_sha256'].items():
        if sha((ROOT/name).read_bytes())!=digest:raise ValueError('Scientific input changed: '+name)
    # Only the scientific inventory selects live timing canonical/transport
    # files, so a unit closing during packaging cannot enter an older snapshot.
    names.update(p.relative_to(ROOT).as_posix() for p in BASE.iterdir() if p.is_file())
    folders=('native-transport','native-qualification','call-audit','call-context',
             'diagnostic-audit','preflight','monitoring','figures','pilot')
    for folder in folders:
        names.update(p.relative_to(ROOT).as_posix() for p in (BASE/folder).rglob('*') if p.is_file())
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'experiments/memory-query-policy-v2').iterdir()
                 if p.is_file() and p.suffix in ('.py','.json','.md') and p.name!='FINAL_REVIEW.md')
    names.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.iterdir() if p.is_file())
    entries={}
    for name in sorted(names):
        path=ROOT/name
        if path.is_symlink() or not path.is_file() or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe portable path')
        entries[name]=path.read_bytes()
    complete=snapshot['dataset_state']=='complete' and units==18
    label='complete' if complete else f'progress-{units}u'
    target=ROOT/f'output/bundles/memory-query-policy-v2-{label}.zip'
    target.parent.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in entries.items():
            info=zipfile.ZipInfo(name,(2026,12,2,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            archive.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    commands=[['experiments/memory-query-policy-v2/report.py','--verify'],
              ['analysis/memory-query-policy-v2/diagnostic.py','--verify'],
              ['analysis/memory-query-policy-v2/call_audit.py'],
              ['analysis/memory-query-policy-v2/call_context.py','--verify'],
              ['experiments/memory-query-policy/report.py','--verify'],
              ['analysis/memory-query-policy-v2/failure_audit.py']]
    checks=[]
    with tempfile.TemporaryDirectory(prefix='h100-sampler-portable-') as directory:
        relocated=Path(directory)
        with zipfile.ZipFile(target) as archive:
            if archive.testzip() is not None:raise ValueError('ZIP member checksum failed')
            archive.extractall(relocated)
        for command in commands:
            result=subprocess.run([sys.executable,'-B',*command],cwd=relocated,capture_output=True,text=True,timeout=120)
            if result.returncode:raise ValueError('Relocated verification failed: '+result.stderr)
            checks.append(dict(command='python3 -B '+' '.join(command),stdout=result.stdout,stderr=result.stderr))
        for name,data in entries.items():
            if (relocated/name).read_bytes()!=data:raise ValueError('Relocated check changed retained bytes: '+name)
    manifest=dict(status='pass',dataset_state=snapshot['dataset_state'],closed_timing_units=units,
        admitted_periods=snapshot['observed_admitted_periods'],registered_timing_units=18,registered_periods=72,
        progress_snapshot=not complete,members=len(entries),zip_bytes=target.stat().st_size,zip_sha256=sha(target.read_bytes()),
        scope='Fresh relocated stdlib verification, including native profile qualification and explicit missing-memory records. No .git/.lab/Git/SSH/GPU/compiler/new native execution.',
        checks=checks,packaging_timestamp_only=True,member_sha256={name:sha(raw) for name,raw in entries.items()})
    target.with_suffix('.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:manifest[k] for k in ('status','dataset_state','closed_timing_units','admitted_periods','members','zip_bytes','zip_sha256')}))


if __name__=='__main__':main()
