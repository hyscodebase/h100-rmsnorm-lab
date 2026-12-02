"""File-only preservation and reproduction of the V1 local admission bug."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/memory-query-policy'
sha=lambda data:hashlib.sha256(data).hexdigest()


def main():
    inventory=json.loads((BASE/'V1_FAILURE_INVENTORY.json').read_bytes())
    for name,digest in inventory['sha256'].items():
        path=ROOT/name
        if path.is_symlink() or sha(path.read_bytes())!=digest:raise ValueError('Original V1 failure byte changed: '+name)
    pin=json.loads((BASE/'PIPELINE_PIN_S2.json').read_bytes())
    for name,digest in pin['controller'].items():
        if sha((ROOT/name).read_bytes())!=digest:raise ValueError('V1 frozen source changed: '+name)
    failure=json.loads((BASE/'ADMISSION_FAILURE.json').read_bytes())
    attempt=BASE/'transport/timing/attempts'/failure['original_receipt']['attempt']
    record=attempt/'downloaded/record.json'
    if sha(record.read_bytes())!=failure['record_sha256']:raise ValueError('Original closed V1 record changed')
    # Fresh interpreter imports only V1 stdlib source and runs its pure-JSON
    # validator. No runtime, capability, native library, SSH or GPU operation.
    code="""import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'experiments/memory-query-policy'))
import protocol as k
record=json.loads(Path(sys.argv[2]).read_bytes())
assert record['supervisor_closed'] is True and record['supervisor_returncode']==0 and len(record['periods'])==4
try:k.validate_completed_record(k.load_plan(),record,mode='timing',pool=1,seed=8101,replay_bursts_per_period=79)
except IndexError as exc:
 assert str(exc)=='list index out of range';print('original_V1_IndexError_reproduced_from_closed_raw_record')
else:raise RuntimeError('Original admission failure no longer reproduces')
assert 'torch' not in sys.modules and 'triton' not in sys.modules and 'runtime' not in sys.modules
"""
    result=subprocess.run([sys.executable,'-B','-c',code,str(ROOT),str(record)],capture_output=True,text=True,timeout=20)
    if result.returncode:raise ValueError('Original V1 failure reproduction differs: '+result.stderr)
    print(json.dumps(dict(status='pass',original_failure_files=inventory['files'],frozen_V1_controls=len(pin['controller']),
        physical_periods=4,admitted_V1_units=0,reproduced=result.stdout.strip(),gpu_execution=False,
        scope='V1 original bytes and local schema failure only; no admission/reclassification as V2 scientific data')))


if __name__=='__main__':main()
