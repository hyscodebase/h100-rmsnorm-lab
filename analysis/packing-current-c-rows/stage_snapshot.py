"""Stage only exported closed diagnostic units plus explicit auxiliary files."""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[2];BASE='results/packing-current-c-rows';base=ROOT/BASE;s=json.loads((base/'summary.json').read_bytes());names=set()
for name,digest in s['inputs_sha256'].items():
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Snapshot input changed: '+name)
    if name.startswith(BASE+'/'):names.add(name)
for path in base.iterdir():
    if path.is_file():names.add(path.relative_to(ROOT).as_posix())
for folder in ('call-audit','call-context','diagnostic-audit','monitoring','preflight','figures','burst-audit','lifecycle-audit','telemetry-audit','across-cohorts'):
    names.update(p.relative_to(ROOT).as_posix() for p in (base/folder).rglob('*') if p.is_file())
names.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.iterdir() if p.is_file())
selection=ROOT/'.lab/packing-current-c-rows/stage.paths';selection.write_bytes(b'\0'.join(n.encode() for n in sorted(names))+b'\0');subprocess.run(['git','add','--pathspec-from-file='+str(selection),'--pathspec-file-nul'],cwd=ROOT,check=True);print(json.dumps(dict(closed_units=s['successful_timing_units'],paths=len(names))))
