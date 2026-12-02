"""Observe this coordinator and publish newly closed units; never submits GPU work."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'experiments/packing-current-c-rows/reviewed-timing-config.json'


def main():
    cfg=json.loads(CFG.read_bytes());state=Path(cfg['local']['state_dir'])
    while True:
        receipts=[json.loads(p.read_bytes()) for p in (state/'timing/attempts').glob('*/receipt.json')]
        closed=sum(r['phase']=='accepted' for r in receipts)
        bad=[r for r in receipts if r['phase'] not in ('started','accepted')]
        if bad:
            print(json.dumps(dict(state='review_required',closed=closed,failures=bad)),flush=True)
            return 2
        published=json.loads((ROOT/'results/packing-current-c-rows/summary.json').read_bytes())['successful_timing_units']
        if closed>published:
            subprocess.run([sys.executable,'-B','analysis/packing-current-c-rows/checkpoint.py','--push'],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-B','analysis/packing-current-c-rows/monitor.py','--stage','timing'],cwd=ROOT,check=True)
        if closed==18:
            print(json.dumps(dict(state='complete',closed_units=18,scope='Closed collection and publication only; final analysis/review still required')),flush=True)
            return 0
        if (state/'PAUSED').exists() and not any(r['phase']=='started' for r in receipts):
            print(json.dumps(dict(state='paused',closed_units=closed)),flush=True)
            return 0
        time.sleep(45)


if __name__=='__main__':raise SystemExit(main())
