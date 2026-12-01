"""CPU-only audit of a preserved transport, including self-consistent mutations."""
import json
from pathlib import Path
import unittest

import protocol as k
import report
from recovery_audit import audit_reconciliation

ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=ROOT/'results/two-physical-c-buffer-pipeline/transport/timing/attempts/timing-p1152-s7602-5b800101-62c9-4aef-b228-96d855cd8988'


class ChangedReader(report.Reader):
    def __init__(self,changes):super().__init__(ROOT);self.changes=changes
    def read(self,path):
        path=self.path(path)
        return self.changes.get(str(path),super().read(path))


class ReconciliationCPU(unittest.TestCase):
    def setUp(self):
        self.request=json.loads((DIRECTORY/'request.json').read_bytes())
        self.receipt=json.loads((DIRECTORY/'receipt.json').read_bytes())

    def test_original_failure_and_later_exact_download_verify(self):
        reader=report.Reader(ROOT)
        self.assertTrue(audit_reconciliation(DIRECTORY,reader,self.request,self.receipt))
        self.assertIn(str((DIRECTORY/'original-failure/ssh.json').relative_to(ROOT)),reader.inventory)
        self.assertIn(str((DIRECTORY/'recovery/command.json').relative_to(ROOT)),reader.inventory)

    def test_self_consistent_command_inventory_cannot_authorize_gpu_command(self):
        command=json.loads((DIRECTORY/'recovery/command.json').read_bytes())
        command['remote_argv'][2]+='\nimport torch # CPU-only adversarial fixture, never executed'
        data=k.canonical(command)
        rec=json.loads((DIRECTORY/'RECONCILIATION.json').read_bytes())
        rec['recovery_sha256']['command.json']=k.sha(data)
        reader=ChangedReader({str(DIRECTORY/'recovery/command.json'):data,str(DIRECTORY/'RECONCILIATION.json'):k.canonical(rec)})
        with self.assertRaisesRegex(ValueError,'exact read-only downloader'):
            audit_reconciliation(DIRECTORY,reader,self.request,self.receipt)

    def test_self_consistent_failure_inventory_cannot_hide_failed_receipt(self):
        old=json.loads((DIRECTORY/'original-failure/receipt.json').read_bytes());old['phase']='accepted'
        data=k.canonical(old);rec=json.loads((DIRECTORY/'RECONCILIATION.json').read_bytes());rec['original_failure_sha256']['receipt.json']=k.sha(data)
        reader=ChangedReader({str(DIRECTORY/'original-failure/receipt.json'):data,str(DIRECTORY/'RECONCILIATION.json'):k.canonical(rec)})
        with self.assertRaisesRegex(ValueError,'original failure'):
            audit_reconciliation(DIRECTORY,reader,self.request,self.receipt)


if __name__=='__main__':unittest.main()
