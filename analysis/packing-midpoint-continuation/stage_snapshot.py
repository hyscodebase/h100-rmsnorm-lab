"""Stage audited snapshot bytes; never stages newly arriving unexported units."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE='results/packing-midpoint-continuation';root=ROOT/BASE
s=json.loads((root/'summary.json').read_bytes());names=set()
for name,digest in s['inputs_sha256'].items():
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Snapshot input changed: '+name)
    if name.startswith(BASE+'/'):names.add(name)
for path in root.iterdir():
    if path.is_file():names.add(path.relative_to(ROOT).as_posix())
for folder in ('burst-audit','telemetry-audit','monitoring','preflight','figures','lifecycle-audit'):
    names.update(p.relative_to(ROOT).as_posix() for p in (root/folder).rglob('*') if p.is_file())
names.add('GOAL.md');names.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.iterdir() if p.is_file())
selection=ROOT/'.lab/packing-midpoint-continuation/stage-snapshot.paths';selection.write_bytes(b'\0'.join(n.encode() for n in sorted(names))+b'\0')
subprocess.run(['git','add','--pathspec-from-file='+str(selection),'--pathspec-file-nul'],cwd=ROOT,check=True)
print(json.dumps(dict(staged_snapshot_units=s['successful_timing_units'],paths=len(names),scope='Only audited canonical/transport units and explicit auxiliary files')))
