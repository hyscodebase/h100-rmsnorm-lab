"""UNEXECUTED public replay example; the recorded run used the private original driver."""
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone

ROOT = Path.cwd().resolve()
NATIVE = 'f8b9d586509e809d1b8edb82cfdf5ed903b8c481'
PROTOTYPE = '74cfaf92fc04a12b80a7bf02bdcf1f86d7f84a66'
PREFIX = 'experiments/current-vllm-qualification/'
SUMMARY = 'results/wait-replay-factorial/summary.json'


def git(*arguments):
    return subprocess.check_output(['git', '-C', str(ROOT), *arguments])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    subprocess.run(['python3', str(ROOT/'experiments/wait-replay-factorial/report.py'), '--verify'],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    native = git('show', NATIVE+':'+SUMMARY)
    if (ROOT/SUMMARY).read_bytes() != native:
        raise ValueError('Reviewed native summary and actual publication differ')
    s = json.loads(native)
    if (s['state'] != 'complete' or s['timing_units'] != 16 or s['qualification_units'] != 4
            or s['complete_arm_sets'] != 4 or s['missing_units'] or s['failed_units']):
        raise ValueError('Complete reviewed native matrix required before server inspection')
    host = git('config', '--local', '--get', 'rmsnorm.host').decode().strip()
    setup = git('config', '--local', '--get', 'rmsnorm.setup').decode().strip()
    if host != 'traithon-h100':
        raise ValueError('Assigned host alias differs')
    names = git('ls-tree', '-r', '--name-only', PROTOTYPE, '--', PREFIX).decode().splitlines()
    payload = {name: git('show', PROTOTYPE+':'+name) for name in names}
    if not names or json.loads(payload[PREFIX+'plan.json'])['registered'] is not False:
        raise ValueError('Use the published disabled preparation only')
    payload['native-summary.json'] = native
    request = dict(scope='CPU-only Linux lifecycle and host inventory, no build or GPU operator work',
                   prototype_revision=PROTOTYPE, native_publication=NATIVE,
                   native_summary_sha256=sha(native), input_sha256={name:sha(data) for name,data in payload.items()})
    payload['request.json'] = (json.dumps(request,sort_keys=True,indent=2)+'\n').encode()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as tar:
        for name,data in payload.items():
            entry=tarfile.TarInfo(name);entry.size=len(data);tar.addfile(entry,io.BytesIO(data))
    script = '''set -eu
umask 077
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tar -xzf - -C "$work"
. "$1" >&2
cd "$work"
export PYTHONDONTWRITEBYTECODE=1
linux_rc=0
python3 experiments/current-vllm-qualification/linux_lifecycle_smoke.py --native-summary native-summary.json --output linux-lifecycle.json > linux-lifecycle-stdout.json 2>linux-lifecycle.stderr || linux_rc=$?
inventory_rc=0
python3 experiments/current-vllm-qualification/inventory.py --native-summary native-summary.json --native-summary-sha256 "$2" --native-data-commit "$3" --scratch /root/Data > inventory.json 2>inventory.stderr || inventory_rc=$?
python3 - "$linux_rc" "$inventory_rc" <<'PY_STATUS'
import json,sys
from pathlib import Path
Path('preflight-status.json').write_text(json.dumps(dict(linux_returncode=int(sys.argv[1]),inventory_returncode=int(sys.argv[2]),gpu_operator_work=False,build=False),sort_keys=True)+'\\n')
PY_STATUS
tar -czf - request.json native-summary.json preflight-status.json linux-lifecycle.json linux-lifecycle-stdout.json linux-lifecycle.stderr inventory.json inventory.stderr
'''
    command=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12',
             '-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3',host,
             shlex.join(['bash','-c',script,'cpu-preflight',setup,sha(native),NATIVE])]
    run = subprocess.run(command,input=archive.getvalue(),capture_output=True,timeout=300)
    destination=ROOT/'results/current-vllm-qualification/preflight'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination.mkdir(parents=True,exist_ok=False)
    (destination/'transport.stderr').write_bytes(run.stderr)
    (destination/'transport-response.tar.gz').write_bytes(run.stdout)
    (destination/'transport.py').write_bytes(Path(__file__).read_bytes())
    if run.returncode:
        raise RuntimeError('CPU preflight transport failed; preserved bytes at '+str(destination))
    expected={'request.json','native-summary.json','preflight-status.json','linux-lifecycle.json','linux-lifecycle-stdout.json',
              'linux-lifecycle.stderr','inventory.json','inventory.stderr'}
    with tarfile.open(fileobj=io.BytesIO(run.stdout),mode='r:gz') as tar:
        if set(tar.getnames()) != expected or any(not m.isfile() for m in tar.getmembers()):
            raise ValueError('Unexpected preflight archive entries')
        for member in tar.getmembers():
            (destination/member.name).write_bytes(tar.extractfile(member).read())
    (destination/'SHA256SUMS').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(destination.iterdir()) if p.is_file()))
    status=json.loads((destination/'preflight-status.json').read_bytes())
    linux=json.loads((destination/'linux-lifecycle.json').read_bytes())
    inventory=json.loads((destination/'inventory.json').read_bytes())
    print(json.dumps(dict(destination=str(destination),status=status,linux_status=linux['status'],
                          linux_cases=[dict(case=c['case'],status=c['status']) for c in linux['cases']],
                          inventory_status=inventory['status'],torch=inventory['current_environment_packages']['torch'],
                          free_bytes=inventory['scratch']['free_bytes']),indent=2))


if __name__ == '__main__':
    main()
