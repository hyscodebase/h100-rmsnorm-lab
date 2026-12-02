"""CPU-only contract checks; no Torch, CUDA, SSH, or Git mutations."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("pipeline_protocol_under_test", HERE / "protocol.py")
k = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(k)


def base_record(mode, pool, seed):
    return dict(study_id=k.STUDY_ID, mode=mode, pool=pool, seed=seed,
                status="qualified" if mode == "pilot" else "measured", gate_passed=True,
                supervisor_closed=True, performance_collection=mode == "timing",
                validation=dict(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                                source_hashes_stable=True, source_pointers_stable=True,
                                graph_topology_valid=True))


def synthetic_positive_fixture():
    """Fabricated CPU-only future closure; never published or GPU evidence."""
    plan = copy.deepcopy(k.load_plan());reg=plan["registration"]
    plan["registered"] = True
    reg.update(prior_ablation_publication_revision="a"*40,prior_ablation_review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/92",
        prior_qualification_report_sha256=k.sha(b"CPU-only synthetic reporter"),matched_predecessor_all_matched=True,
        qualified_candidate_codegen=dict(num_warps=4,n_regs=23,n_spills=0,artifact_sha256={"ptx":"b"*64,"cubin":"c"*64}))
    summary = json.loads((k.ROOT/"results/current-vllm-rounding-ablation/summary.json").read_bytes())
    pin=json.loads((k.ROOT/"results/current-four-physical-qualification/SOURCE_PIN.json").read_bytes())
    summary["study_id"]="current-vllm-four-physical-qualification-20261201"
    summary["source"].update(qualification_revision=reg["prior_ablation_qualification_revision"],
        candidate_revision=reg["prior_ablation_candidate_revision"],manifest_sha256=reg["prior_ablation_manifest_sha256"],
        extension_sha256=reg["prior_ablation_extension_sha256"],pin_sha256=reg["prior_ablation_source_pin_sha256"],
        source_identity_sha256=reg["prior_qualification_source_identity_sha256"],controller=pin["controller"],
        reporter_sha256=reg["prior_qualification_report_sha256"])
    for unit in summary["units"]:
        unit["seed"]={6700:6900,6701:6901}.get(unit["seed"],unit["seed"])
        unit.update(normalized_output_bit_mismatches=0,updated_residual_bit_mismatches=0)
    summary["totals"]={phase:dict(comparisons=128,passed=128,failed=0,normalized_output_bit_mismatches=0,
        updated_residual_bit_mismatches=0) for phase in ("first_pass","matched_recheck")}
    audit=dict(all_matched=True,C_reference_all_matched=True,new_candidate_all_matched=True,CPU_ONLY_SYNTHETIC=True)
    summary["matched_predecessor"]=audit
    summary["candidate_codegen_by_unit"]=[dict(rows=u["rows"],seed=u["seed"],**copy.deepcopy(reg["qualified_candidate_codegen"])) for u in summary["units"]]
    summary["candidate_binary_identities"]=["c"*64]
    reg["prior_ablation_summary_sha256"]=k.sha(k.canonical(summary))
    reg["matched_predecessor_sha256"]=k.sha(k.canonical(audit))
    return plan,summary,audit


class ProtocolTests(unittest.TestCase):
    def pilot(self):
        import contract
        r=base_record('pilot',None,8400);r['timed_backends']={'A':'qualified_current_C','B':'original_four_physical'};r['supervisor_returncode']=0;r['public_proof']={'eligibility_sha256':'d'*64,'CPU_ONLY_SYNTHETIC':True}
        conditions=[]
        for rows in (512,2048):
            for backend in 'AB':
                for pool in (1,64,1152):
                    samples=[dict(replay_count=8,wall_seconds=.11 if rows==512 else .41,cuda_event_seconds=.1 if rows==512 else .4,validation={'active_pool_outputs_bit_exact':True}) for _ in range(5)]
                    conditions.append(dict(rows=rows,backend=backend,pool=pool,samples=samples,pre_validation=[{'active_pool_outputs_bit_exact':True} for _ in range(5)]))
        r['periods']=[];r['pilot_conditions']=conditions;r['calibration']=contract.calibrate(conditions);r['compiled_codegen']={name:{'CPU_ONLY_SYNTHETIC':True,'label':name} for name in ('reset_m512','reset_m2048')};return r
    def test_false_registration_refuses_before_positive_publication_reads(self):
        p=k.load_plan();p['registered']=False  # Explicit negative fixture in either live phase.
        with mock.patch.object(k,'_git_blob',side_effect=AssertionError('No Git before registration')) as git:
            with self.assertRaisesRegex(ValueError,'registered=false'):k.verify_positive_prerequisite(p)
            git.assert_not_called()
    def test_outer_true_cannot_override_inner_false(self):
        p=k.load_plan();p['registered']=True;p['row_factorial']['registered']=False
        with mock.patch('contract.load_plan',return_value=p['row_factorial']):
            with self.assertRaisesRegex(ValueError,'registered=false'):k.require_registered(p)
    def test_original_operator_and_byte_unit_literals_are_fixed(self):
        p=k.load_plan();old=json.loads((k.ROOT/'experiments/four-physical-c-buffer-pipeline/plan.json').read_bytes())
        self.assertEqual(p['operator'],old['operator'])
        import campaign
        self.assertEqual(campaign.MAX_ARCHIVE,64*(1<<20));self.assertEqual(campaign.MAX_MEMBER,16*(1<<20))
        current=dict(p['registration']);original=dict(old['registration']);current.pop('issue_url');original.pop('issue_url');self.assertEqual(current,original)
        p['operator']['candidate_kernel_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'frozen workload'):k.validate_plan(p)
    def test_positive_four_variant_and_codegen_tampering(self):
        p,s,_=synthetic_positive_fixture();k.validate_positive_ablation_summary(s,p['registration'])
        for field,value in [('num_warps',2),('n_regs',99),('n_spills',1)]:
            altered=copy.deepcopy(s);altered['candidate_codegen_by_unit'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):k.validate_positive_ablation_summary(altered,p['registration'])
    def test_parent_incomplete_refuses_before_reads(self):
        import parent_evidence
        read=mock.Mock(side_effect=AssertionError('No parent read before closed publication metadata'))
        metadata=copy.deepcopy(k.load_plan()['row_factorial']['registration']);metadata['preceding_active_study'].update(sha256=None,publication_revision=None)
        with self.assertRaisesRegex(ValueError,'Completed preceding GPU cohort'):
            parent_evidence.check(k.ROOT,metadata,read=read)
        read.assert_not_called()
    def test_publication_report_bytes_checked_before_runtime_import(self):
        p,s,a=synthetic_positive_fixture();reg=p['registration'];payload={reg['prior_ablation_summary_path']:k.canonical(s),reg['matched_predecessor_path']:k.canonical(a),reg['prior_qualification_report_path']:b'CPU-only synthetic reporter'}
        for name in ('SOURCE_PIN.json','SOURCE_IDENTITY.json','BUILD_MANIFEST.json'):
            relative='results/current-four-physical-qualification/'+name;payload[relative]=(k.ROOT/relative).read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,raw in payload.items():q=root/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(raw)
            # Isolate publication checking; registration/parent refusal is covered above.
            with mock.patch.object(k,'require_registered'),mock.patch('parent_evidence.check',return_value=[{'CPU_ONLY_SYNTHETIC':True}]),mock.patch.object(k,'_git_blob',side_effect=lambda _root,_rev,name:payload[name]):
                k.verify_positive_prerequisite(p,root=root)
                (root/reg['prior_qualification_report_path']).write_bytes(b'changed')
                with self.assertRaises(ValueError):k.verify_positive_prerequisite(p,root=root)
    def test_pilot_requires_all_twelve_unique_conditions_and_full_output_flags(self):
        p=k.load_plan();r=self.pilot();k.validate_completed_record(p,r,mode='pilot',pool=None,seed=8400)
        for kind in ('missing','duplicate','pre_validation'):
            bad=copy.deepcopy(r)
            if kind=='missing':bad['pilot_conditions'].pop()
            elif kind=='duplicate':bad['pilot_conditions'][-1]=copy.deepcopy(bad['pilot_conditions'][0])
            else:bad['pilot_conditions'][0]['pre_validation'][0]['active_pool_outputs_bit_exact']=False
            with self.subTest(kind=kind),self.assertRaises(ValueError):k.validate_completed_record(p,bad,mode='pilot',pool=None,seed=8400)
    def test_timing_requires_all_eight_size_order_work_and_full_tail_checks(self):
        from test_report import timing_record
        p=k.load_plan();r=timing_record(p,1,8401);fixed={str(v['rows']):v['replay_bursts'] for v in r['periods']}
        k.validate_completed_record(p,r,mode='timing',pool=1,seed=8401,replay_bursts_per_period=fixed)
        for kind in ('missing','row','work','tail'):
            bad=copy.deepcopy(r)
            if kind=='missing':bad['periods'].pop()
            elif kind=='row':bad['periods'][0]['rows']=768
            elif kind=='work':bad['periods'][0]['graph_replays']+=8
            else:bad['periods'][0]['validation']['element_comparisons']-=512*4096
            with self.subTest(kind=kind),self.assertRaises(ValueError):k.validate_completed_record(p,bad,mode='timing',pool=1,seed=8401,replay_bursts_per_period=fixed)
    def test_timing_pin_requires_exact_published_pilot_and_both_reset_identities(self):
        p=k.load_plan();r=self.pilot();raw=k.canonical(r);name='results/packing-current-c-rows/pilot/record.json';pub='a'*40
        pin=dict(schema_version=1,study_id=k.STUDY_ID,state='frozen',plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),eligibility_sha256='d'*64,pilot_seed=8400,pool_sizes=[1,64,1152],row_sizes=[512,2048],pilot_record_path=name,pilot_record_sha256=k.sha(raw),pilot_publication_revision=pub,pilot_public_proof=r['public_proof'],calibration=r['calibration'],reset_codegen=r['compiled_codegen'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/name;path.parent.mkdir(parents=True);path.write_bytes(raw);target=root/'pin.json';target.write_bytes(k.canonical(pin))
            with mock.patch.object(k,'_git_blob',return_value=raw):k.validate_timing_pin(p,target,eligibility_sha256='d'*64,root=root)
            with mock.patch.object(k,'_git_blob',return_value=b'changed'):
                with self.assertRaises(ValueError):k.validate_timing_pin(p,target,eligibility_sha256='d'*64,root=root)
            pin['reset_codegen']['reset_m512']={'changed':True};target.write_bytes(k.canonical(pin))
            with mock.patch.object(k,'_git_blob',return_value=raw):
                with self.assertRaises(ValueError):k.validate_timing_pin(p,target,eligibility_sha256='d'*64,root=root)

if __name__=='__main__':unittest.main()
