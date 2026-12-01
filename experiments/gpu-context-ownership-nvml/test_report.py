"""Private synthetic transport/relocation tests; no native GPU measurements."""
import copy
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest import mock

import protocol as k
import report as r
from test_protocol import fixture


class OfflineReportCPU(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='context-owner-report-CPU-')
        self.root=Path(self.temp.name);self.result=self.root/r.RESULT;self.result.mkdir(parents=True)
        for name in [*k.CONTROL_NAMES,'experiments/gpu-context-ownership-nvml/report.py','experiments/gpu-context-ownership-nvml/test_report.py',
                     k.PARENT_ENERGY_PATH,k.PARENT_PILOT_PATH,k.PARENT_CONTEXT_PATH,k.PARENT_V2_PATH,k.PARENT_ENERGY_COUNTER_PATH]:
            out=self.root/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(k.ROOT/name,out)
        self.plan_path=self.root/'experiments/gpu-context-ownership-nvml/plan.json'
        plan=k.strict_json(self.plan_path.read_bytes());plan['registered']=True
        self.plan_path.write_bytes(k.canonical(plan)+b'\n')
        pin=dict(schema_version=1,study_id=k.STUDY_ID,source_revision='a'*40,plan_sha256=k.sha(self.plan_path.read_bytes()),
            controller={name:k.sha((self.root/name).read_bytes()) for name in k.CONTROL_NAMES},
            dependencies={k.PARENT_ENERGY_COUNTER_PATH:k.PARENT_ENERGY_COUNTER_SHA256})
        (self.result/'SOURCE_PIN.json').write_bytes(k.canonical(pin)+b'\n')
        self.patch=mock.patch.object(k,'PLAN_PATH',self.plan_path);self.patch.start()
        self.plan,self.record=fixture()
        self.record['public_proof']=r.source_inputs(r.Reader(self.root),r.RESULT)[1]
        self.write_transport()

    def tearDown(self):self.patch.stop();self.temp.cleanup()

    def write_transport(self):
        raw=k.canonical(self.record)+b'\n';(self.result/'record.json').write_bytes(raw)
        base=self.result/'transport';base.mkdir(exist_ok=True)
        proof=self.record['public_proof']
        request=dict(source_pin_sha256=proof['source_pin_sha256'],source_revision=proof['source_revision'],scope='CPU SYNTHETIC')
        metadata=dict(source_pin_sha256=proof['source_pin_sha256'],cli_returncode=self.record['supervisor_returncode'])
        files={'record.json':raw,'transport.json':k.canonical(metadata),'stdout':b'CPU synthetic supervisor output','stderr':b''}
        stream=io.BytesIO()
        with tarfile.open(fileobj=stream,mode='w:gz') as a:
            for name,data in files.items():
                entry=tarfile.TarInfo(name);entry.size=len(data);a.addfile(entry,io.BytesIO(data))
        (base/'ssh.stdout.tar.gz').write_bytes(stream.getvalue());(base/'request.json').write_bytes(k.canonical(request))
        (base/'ssh.json').write_bytes(k.canonical(dict(returncode=0,timed_out=False)));(base/'ssh.stderr').write_bytes(b'')
        d=base/'downloaded';d.mkdir(exist_ok=True)
        for name,data in files.items():
            if name!='record.json':(d/name).write_bytes(data)

    def test_positive_and_relocated_bytes_reproduce_without_git_or_lab(self):
        with mock.patch('subprocess.run',side_effect=AssertionError('Offline report must not execute subprocesses')):
            summary,outputs=r.build(root=self.root)
        self.assertEqual(summary['dataset_state'],'qualified');self.assertEqual(summary['contexts_observed'],3)
        self.assertEqual(summary['known_completed_graph_fill_nodes'],12288)
        destination=self.root/'relocated';shutil.copytree(self.root,destination,ignore=shutil.ignore_patterns('relocated'))
        self.assertFalse((destination/'.git').exists());self.assertFalse((destination/'.lab').exists())
        with mock.patch.object(k,'PLAN_PATH',destination/'experiments/gpu-context-ownership-nvml/plan.json'):
            relocated,other=r.build(root=destination)
        self.assertEqual(summary,relocated);self.assertEqual(outputs,other)

    def test_archive_canonical_and_extracted_mutations_refuse(self):
        (self.result/'record.json').write_bytes((self.result/'record.json').read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Archive/canonical'):r.build(root=self.root)
        self.write_transport();(self.result/'transport/downloaded/stdout').write_bytes(b'altered')
        with self.assertRaisesRegex(ValueError,'Extracted transport'):r.build(root=self.root)

    def test_source_and_request_pin_mutations_refuse(self):
        original=self.plan_path.read_bytes();self.plan_path.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError,'plan differs'):r.build(root=self.root)
        self.plan_path.write_bytes(original)
        p=self.result/'transport/request.json';request=k.strict_json(p.read_bytes());request['source_pin_sha256']='0'*64;p.write_bytes(k.canonical(request))
        with self.assertRaisesRegex(ValueError,'request source'):r.build(root=self.root)

    def test_closed_inconclusive_preserves_completed_work_without_positive_claim(self):
        self.record['contexts']=self.record['contexts'][:1]
        self.record.update(status='inconclusive',gate_passed=False,supervisor_returncode=3,inconclusive_reason='CPU fixture restore failed')
        self.write_transport();s,_=r.build(root=self.root)
        self.assertEqual(s['dataset_state'],'inconclusive');self.assertFalse(s['validation']['qualified'])
        self.assertEqual(s['known_completed_graph_fill_nodes'],4096)

    def test_unknown_partial_work_is_not_counted_as_completed(self):
        c=self.record['contexts'][0];c.pop('child_done');self.record['contexts']=[c]
        self.record.update(status='inconclusive',gate_passed=False,supervisor_returncode=3,inconclusive_reason='CPU fixture child interrupted')
        self.write_transport();s,outputs=r.build(root=self.root)
        self.assertEqual(s['known_completed_graph_fill_nodes'],0)
        self.assertIn(b'known fixed work completed=False',outputs['REPORT.md'])

    def test_raw_process_table_tamper_cannot_pass_qualified(self):
        self.record['contexts'][0]['pre_samples'][0]['processes'][0]['pid']=999
        self.write_transport()
        with self.assertRaisesRegex(ValueError,'original native buffers'):r.build(root=self.root)

    def test_owner_annotation_cannot_override_original_process_evidence(self):
        self.record['contexts'][0]['reported_owner']={'pid':999,'process_name':'invented'}
        self.write_transport()
        with self.assertRaisesRegex(ValueError,'owner annotation'):r.build(root=self.root)

    def test_archive_links_and_traversal_are_not_extracted(self):
        for name,kind in [('../outside',tarfile.REGTYPE),('link',tarfile.SYMTYPE)]:
            stream=io.BytesIO()
            with tarfile.open(fileobj=stream,mode='w:gz') as a:
                entry=tarfile.TarInfo(name);entry.type=kind;entry.linkname='../outside';a.addfile(entry)
            with self.assertRaises(ValueError):r.unpack(stream.getvalue())


if __name__=='__main__':unittest.main()
