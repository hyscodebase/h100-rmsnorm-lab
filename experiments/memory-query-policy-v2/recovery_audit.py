"""Portable file-only audit of a reconciled download; no launch API."""
import base64
from datetime import datetime
from pathlib import Path
import shlex
import campaign as c
import protocol as k
from recover_closed_transport import REMOTE


def audit_reconciliation(directory, reader, request, receipt):
    """Portable file-only audit; Reader inventories every provenance byte."""
    directory=Path(directory)
    markers=('original-failure','recovery','RECONCILIATION.json')
    if not any((directory/name).exists() for name in markers): return False
    rec=reader.json(directory/'RECONCILIATION.json')
    original=directory/'original-failure';recovery=directory/'recovery'
    old_names={'receipt.json','request.json','ssh.json','ssh.stdout.tar.gz','ssh.stderr'}
    new_names={'command.json','ssh.json','ssh.stdout.tar.gz','ssh.stderr'}
    if (set(rec['original_failure_sha256'])!=old_names or set(rec['recovery_sha256'])!=new_names
            or {p.name for p in original.iterdir()}!=old_names or {p.name for p in recovery.iterdir()}!=new_names
            or rec['gpu_cli_reexecuted'] is not False
            or rec['downloader_sha256']!=k.sha(reader.read(Path(__file__).with_name("recover_closed_transport.py")))):
        raise ValueError('Reconciliation inventory/source differs')
    for folder,inventory in ((original,rec['original_failure_sha256']),(recovery,rec['recovery_sha256'])):
        for name,digest in inventory.items():
            if k.sha(reader.read(folder/name))!=digest: raise ValueError('Reconciliation retained bytes changed')
    old=reader.json(original/'receipt.json')
    if (old['phase']!='aborted' or old['error']!='ValueError: SSH/transport failure; preserve uncertain remote progress without retry'
            or any(old[n]!=receipt[n] for n in ('attempt','binding_sha256','mode','pool','seed','started_utc'))
            or old['error']!=receipt.get('original_transport_error')
            or reader.json(original/'request.json')!=request
            or reader.json(original/'ssh.json')!={'returncode':255,'timed_out':False}
            or reader.json(recovery/'ssh.json')!={'returncode':0,'timed_out':False}):
        raise ValueError('Reconciliation original failure or recovered status differs')
    command=reader.json(recovery/'command.json')
    expected=[request['python'],'-c',REMOTE,base64.b64encode(k.canonical(request)).decode('ascii')]
    argv=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12',
          '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',c.HOST,shlex.join(expected)]
    if command['remote_argv']!=expected or command['argv']!=argv or command['gpu_cli_executed'] is not False:
        raise ValueError('Recovery was not the exact read-only downloader')
    times=[datetime.fromisoformat(value) for value in (old['finished_utc'],command['started_utc'],rec['accepted_utc'],receipt['finished_utc'])]
    if any(t.tzinfo is None for t in times) or times!=sorted(times):
        raise ValueError('Failure/download/reconciliation timestamps differ')
    for name in ('ssh.json','ssh.stdout.tar.gz','ssh.stderr'):
        if reader.read(directory/name)!=reader.read(recovery/name): raise ValueError('Accepted transport differs from recovery')
    return True
