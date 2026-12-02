"""Publish closed continuation transports only; never launches or queries GPU."""
import json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/packing-midpoint-continuation'))
import continuation_contract as cc
c=cc.c
cfg_path=ROOT/cc.NS/'reviewed-config.json';cfg=json.loads(cfg_path.read_bytes());state=Path(cfg['local']['state_dir'])/'timing';out=ROOT/cc.BASE

def copy(source,target):
    if source.is_symlink() or not source.is_file():raise ValueError('Unsafe closed evidence')
    raw=source.read_bytes()
    if target.exists() and target.read_bytes()!=raw:raise ValueError('Published immutable evidence changed: '+str(target))
    if not target.exists():c.atomic(target,raw)

if not (state/'binding.json').exists():print('No continuation binding yet');raise SystemExit(0)
copy(state/'binding.json',out/'transport/timing/binding.json');copy(cfg_path,out/'transport/timing/campaign-config.json')
closed=0
for receipt_path in sorted((state/'attempts').glob('*/receipt.json')):
    receipt=json.loads(receipt_path.read_bytes())
    if receipt['phase']=='started':continue
    folder=receipt_path.parent
    for path in folder.rglob('*'):
        if path.is_file():copy(path,out/'transport/timing/attempts'/folder.name/path.relative_to(folder))
    closed+=receipt['phase']=='accepted'
for flag in ('PAUSED',):
    source=state.parent/flag;target=out/'transport'/flag
    if source.exists():c.atomic(target,source.read_bytes())
    elif target.exists():target.unlink()
for command in ([sys.executable,'-B','experiments/packing-midpoint-continuation/report.py'],[sys.executable,'-B','experiments/packing-midpoint-continuation/report.py','--verify']):subprocess.run(command,cwd=ROOT,check=True)
print(json.dumps(dict(closed_new_units=closed,total_closed_units=11+closed)))
