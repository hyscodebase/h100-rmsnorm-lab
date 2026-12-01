"""Offline textual PTX-site inventory; not dynamic instructions or hardware counters."""
import collections
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/'results/four-two-packing-pipeline'
PILOT_SHA='d36a6490d14eff2cbf1f902e5ecac6bdc00f931333e5d91696c0eb09297c6723'
raw=(RESULT/'pilot/record.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==PILOT_SHA
record=json.loads(raw)
assert record['status']=='qualified' and record['supervisor_closed'] is True
transport=list((RESULT/'transport/pilot/attempts').glob('*/downloaded'))
assert len(transport)==1
rows=[]
for label in ('packing_four','candidate','reset'):
    meta=record['compiled_codegen'][label];digest=meta['artifact_sha256']['ptx']
    names=[n for n,d in record['compiled_artifacts'].items() if n.startswith(label+'-') and n.endswith('.ptx') and d['sha256']==digest]
    assert len(names)==1
    payload=(transport[0]/'record-artifacts'/names[0]).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==digest
    source=payload.decode();sites=collections.Counter();predicated=0
    for line in source.splitlines():
        line=line.split('//',1)[0].strip()
        match=re.match(r'^(@!?%[A-Za-z0-9_]+\s+)?([A-Za-z][A-Za-z0-9_.]*)(?:\s|;)',line)
        if match:
            sites[match.group(2)]+=1;predicated+=int(bool(match.group(1)))
    launch=re.search(r'\.((?:max|req)ntid)\s+(\d+(?:\s*,\s*\d+){0,2})',source)
    assert launch is not None
    directive=launch.group(1);bound=list(map(int,re.findall(r'\d+',launch.group(2))))
    assert bound[0]==meta['num_warps']*32 and all(v==1 for v in bound[1:])
    rows.append(dict(label=label,ptx_sha256=digest,cubin_sha256=meta['artifact_sha256']['cubin'],
        compiled_num_warps=meta['num_warps'],compiled_physical_registers_per_thread=meta['n_regs'],compiled_spills=meta['n_spills'],
        ptx_thread_directive=directive,ptx_declared_thread_dimensions=bound,textual_instruction_sites=sum(sites.values()),predicated_textual_sites=predicated,
        opcode_sites=dict(sorted(sites.items())),source_path=str((transport[0]/'record-artifacts'/names[0]).relative_to(ROOT))))
out=RESULT/'static-artifacts';out.mkdir(exist_ok=True)
summary=dict(scope='Post-hoc textual PTX instruction-site inventory from the closed pilot. Counts are static compiler-representation sites, not executed instructions, cycles, FLOPs, memory transactions, occupancy or causal performance explanations.',pilot_sha256=PILOT_SHA,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),artifacts=rows)
(out/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
text='# Static compilation evidence\n\n'+summary['scope']+'\n\n|Artifact|Compiled warps|Physical registers/thread|Spills|PTX thread directive|Textual PTX sites|\n|---|---:|---:|---:|---|---:|\n'
for row in rows:
    text+='|'+row['label']+'|'+str(row['compiled_num_warps'])+'|'+str(row['compiled_physical_registers_per_thread'])+'|'+str(row['compiled_spills'])+'|'+'.'+row['ptx_thread_directive']+' '+str(row['ptx_declared_thread_dimensions'])+'|'+str(row['textual_instruction_sites'])+'|\n'
text+='\nPhysical register/spill values come from the actual compiled-kernel metadata, not PTX virtual-register declarations. The declared PTX thread count agrees with the compiled metadata. The simple parser counts instruction lines once, including predicated/branch sites; loops, active lanes, compiler lowering, vector widths and data-dependent execution are not expanded. No comparison with a C instruction trace is implied. The frozen runtime/source, measured work and engineering decision are unchanged.\n'
(out/'README.md').write_text(text)
print(json.dumps({r['label']:{k:r[k] for k in ('compiled_num_warps','compiled_physical_registers_per_thread','compiled_spills','ptx_thread_directive','ptx_declared_thread_dimensions','textual_instruction_sites')} for r in rows}))
