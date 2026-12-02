"""Copy closed coordinator evidence into an offline-verifiable public snapshot."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/process-sampler-diagnostic';BASE=ROOT/'results/process-sampler-diagnostic'
sys.path.insert(0,str(ROOT/NS));import campaign as c

def copy(source,target):
    if source.is_symlink() or not source.is_file():raise ValueError('Unsafe closed source')
    raw=source.read_bytes()
    if target.exists() and target.read_bytes()!=raw:raise ValueError('Published closed evidence changed')
    if not target.exists():c.atomic(target,raw)

p=argparse.ArgumentParser();p.add_argument('--stage',choices=('pilot','timing'),required=True);a=p.parse_args();config_path=ROOT/NS/('reviewed-'+a.stage+'-config.json');cfg=json.loads(config_path.read_bytes());state=Path(cfg['local']['state_dir'])/a.stage
copy(state/'binding.json',BASE/'transport'/a.stage/'binding.json');copy(config_path,BASE/'transport'/a.stage/'campaign-config.json')
closed=0
for receipt_path in sorted((state/'attempts').glob('*/receipt.json')):
    receipt=json.loads(receipt_path.read_bytes())
    if receipt['phase']=='started':continue
    for path in receipt_path.parent.rglob('*'):
        if path.is_file():copy(path,BASE/'transport'/a.stage/'attempts'/receipt_path.parent.name/path.relative_to(receipt_path.parent))
    if receipt['phase']=='accepted':
        name=c.key(receipt['mode'],receipt['pool'],receipt['seed'])+'.json';copy(Path(cfg['local']['results_dir'])/a.stage/'records'/name,BASE/'collected'/a.stage/'records'/name);closed+=1
command=[sys.executable,'-B',NS+'/report.py']+(['--stage','pilot'] if a.stage=='pilot' else [])
subprocess.run(command,cwd=ROOT,check=True);subprocess.run(command+['--verify'],cwd=ROOT,check=True);print(json.dumps(dict(stage=a.stage,closed=closed)))
