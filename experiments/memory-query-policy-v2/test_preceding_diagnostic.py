"""Synthetic CPU parent-publication gates; no native or scientific evidence."""
import copy
import json
import unittest

import native_proof as n
import protocol


def fixture():
    plan=copy.deepcopy(protocol.load_plan());name='results/process-sampler-diagnostic/CPU_ONLY.txt';data=b'CPU_ONLY_SYNTHETIC'
    summary=dict(study_id='isolated-process-telemetry-diagnostic-20261201',registered=True,dataset_state='complete',
        successful_timing_units=18,observed_admitted_periods=72,recommendations=[{'eligible':False}],
        source=dict(qualification_revision='813878072ebde09a945ce2c4f84b73ff799eecf6',pipeline_pin_sha256='7ebfc7da66104d28b4687ccfc419794069fee1bb3532b5e6c1c7849ed888ef81'),
        inputs_sha256={name:n.sha(data)})
    files={name:data}
    def save():
        raw=json.dumps(summary).encode();path='results/process-sampler-diagnostic/summary.json';files[path]=raw
        plan['sampler_diagnostic']['preceding_diagnostic'].update(sha256=n.sha(raw),publication_revision='a'*40)
    save();return plan,summary,files,save


class ParentGateCPU(unittest.TestCase):
    def test_complete_negative_operational_outcome_is_valid_parent(self):
        plan,summary,files,save=fixture();r=n.closed_diagnostic(plan,None,read=files.__getitem__,published=lambda rev,name:files[name])
        self.assertEqual(r['retained_inputs'],1)

    def test_partial_cohort_cannot_activate_followup(self):
        plan,summary,files,save=fixture();summary['successful_timing_units']=17;save()
        with self.assertRaisesRegex(ValueError,'incomplete'):n.closed_diagnostic(plan,None,read=files.__getitem__)

    def test_changed_literal_publication_or_input_is_rejected(self):
        plan,summary,files,save=fixture()
        with self.assertRaisesRegex(ValueError,'literal publication'):n.closed_diagnostic(plan,None,read=files.__getitem__,published=lambda rev,name:b'changed')
        files['results/process-sampler-diagnostic/CPU_ONLY.txt']=b'changed'
        with self.assertRaisesRegex(ValueError,'retained input changed'):n.closed_diagnostic(plan,None,read=files.__getitem__)

    def test_predecessor_source_cannot_be_substituted(self):
        plan,summary,files,save=fixture();summary['source']['qualification_revision']='c'*40;save()
        with self.assertRaisesRegex(ValueError,'identity differs'):n.closed_diagnostic(plan,None,read=files.__getitem__)


if __name__=='__main__':unittest.main()
