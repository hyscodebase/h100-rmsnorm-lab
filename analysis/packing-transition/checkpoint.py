"""Publish one closed scientific snapshot; never submits GPU/native work."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/packing-transition';BASE=ROOT/'results/packing-transition'
sys.path.insert(0,str(ROOT/NS));import protocol as k

def run(*args):return subprocess.run(list(args),cwd=ROOT,check=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--push',action='store_true');args=parser.parse_args()
    pin=k.pipeline_pin_identity(k.load_plan(),BASE/'PIPELINE_PIN.json')
    if pin['pipeline_pin_sha256']!='26834a52ab0d627344aadf2a341f6e0180f9ee06b1d73890d6878713456259df':raise ValueError('Registered source pin differs')
    run(sys.executable,'-B','analysis/packing-transition/publish.py','--stage','timing')
    run(sys.executable,'-B','analysis/packing-transition/audit.py')
    run(sys.executable,'-B',NS+'/telemetry_audit.py','--output-dir','results/packing-transition/telemetry-audit')
    s=json.loads((BASE/'summary.json').read_bytes());b=json.loads((BASE/'burst-audit/inventory.json').read_bytes());a=json.loads((BASE/'telemetry-audit/AUDIT.json').read_bytes());g=next(x for x in a['groups'] if x['group']=='all')
    n=s['successful_timing_units'];periods=s['observed_admitted_periods']
    text=f'''# Held-out timing snapshot\n\nState:{s['dataset_state']}; **{n}/18accepted units,{periods}/144periods**. All scientific exports reproduce from authenticated closed transport; all{b['bursts']}R8bursts remain. Measured CUDA events:{s['total_admitted_cuda_event_seconds']/60:.3f}min; measured wall:{s['total_admitted_period_wall_seconds']/60:.3f}min. Sensor starts:{g['sample_count']}; internal gaps>1.5s:{g['internal_gaps_over_1_5_seconds']}; query-end overruns:{g['query_end_after_period_end_count']}. These are measured-period observations, not whole-session/time-weighted utilization or energy.\n\nSource15controls2018c53488ff9ba831186cb5a8b64b1558d57530/PIPELINE_PIN26834a52ab0d627344aadf2a341f6e0180f9ee06b1d73890d6878713456259df and native42e641dcff154ea2207cc2acba40c7afcae1d981 stay frozen through18fresh8301..8306×3pool units. TIMING_PIN4c49c256c2e4d0b1115187740e3f1b80e032a5f3e8203bba3242ff552afd89ce fixes284/79R8at768/2048rows from published8300pilot55883d79ca0c4e9e06f89d082b613201b5075822. Original full-memory telemetry and5%rules stay separate from performance components. No partial final judgment.\n\n75Mac/actual75Linux CPU/source/build checks belong to source2018c53488ff9ba831186cb5a8b64b1558d57530; matching native/Mac timing proofs precede GPU collection. Sevenauxiliary corruption/missing-field/owned-stop CPUchecks pass. First portable1-unit snapshot passed4fresh-directory scientific/burst/complete-parent checks with every extracted byte unchanged. Intermediate ZIPis local; raw evidence and proof receipts are published.\n\nLocal setup/auxiliary rejections and corrections are preserved under preflight:historical literal/byte-unit substitution,old sensor-reporter fingerprint and omitted parent exports during initial packaging. These did not change frozen runtime/admission/criteria/native source or rerun GPU data. One SSH255after the original eighth unit closed was recovered read-only with its original failure bytes and exact-command/inventory/timestamp audit retained. Implementing-root reviews and CPU checks are not independent human review or GitHub CI.\n'''
    (ROOT/NS/'STATUS.md').write_text(text)
    if args.push:
        run(sys.executable,'-B','analysis/packing-transition/stage_snapshot.py')
        run('git','add',NS+'/STATUS.md')
        run('git','diff','--cached','--check','--','.',':!**/*.svg')
        changed=subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode
        if changed==1:
            run('git','commit','-q','-m',f'Record {n} closed matched packing units with complete burst and sensor evidence')
            run('git','push','-q','origin','HEAD')
        elif changed!=0:raise ValueError('Git staged-state inspection failed')
    print(json.dumps(dict(status='pass',closed_units=n,periods=periods,R8_bursts=b['bursts'],pushed=args.push)))
if __name__=='__main__':main()
