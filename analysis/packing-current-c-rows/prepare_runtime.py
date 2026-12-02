"""Local CPU-only source composition; never activates native/GPU work."""
import ast,re,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];DST=ROOT/'experiments/packing-current-c-rows'
plan=json.loads((DST/'plan.json').read_bytes())
if plan.get('registered') is True or plan.get('row_factorial',{}).get('registered') is True:raise ValueError('Source composition is allowed only before registration')

def function(text,name):
 n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
 return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace_function(text,name,value):
 n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name);lines=text.splitlines(keepends=True);lines[n.lineno-1:n.end_lineno]=[value+'\n'];return ''.join(lines)
s=(ROOT/'experiments/packing-row-factorial/runtime.py').read_text()
s=s.replace('experiments/packing-row-factorial/','experiments/packing-current-c-rows/').replace('results/packing-row-factorial/','results/packing-current-c-rows/')
s=replace_function(s,'_save_codegen',function((ROOT/'experiments/four-physical-c-buffer-pipeline/runtime.py').read_text(),'_save_codegen'))
left=s.index('    from packing_loader import load_pair');right=s.index('    record["loaded_schema"] = schema',left)
s=s[:left]+'''    candidate=q.load_candidate(protocol.ROOT)
    current_c=lambda x,r,w:operator(x,r,w,1e-6)
    record["timed_backends"]={"A":"qualified_current_C","B":"original_four_physical"}
'''+s[right:]
s=s.replace('                     expected_four_codegen=plan["registration"]["packing_A"]["qualified_candidate_codegen"],\n','')
s=s.replace('four_candidate','current_c')
s=s.replace("(('candidate',warm_candidate,'expected_candidate_codegen'),('packing_four',warm_four,'expected_four_codegen'))","(('candidate',warm_candidate,'expected_candidate_codegen'),)")
s=s.replace("                warm_four=current_c(*state['row_views'][rows]['A'][0],weight)","                warm_c=current_c(*state['row_views'][rows]['A'][0],weight)\n                if warm_c is not None:raise RuntimeError('Qualified in-place C operator unexpectedly returned a JIT object')")
s=s.replace('            kernels[id(returned)] = ("candidate" if backend == "B" else "packing_four", returned)', '''            if backend=="A":
                if returned is not None:raise RuntimeError("C baseline capture returned a JIT object")
            elif returned is None:raise RuntimeError("Four-physical candidate lacks actual codegen")
            else:kernels[id(returned)]=("candidate",returned)''')
s=s.replace('candidate=not label.startswith("reset_m")','candidate=label=="candidate"').replace('state["expected_candidate_codegen"] if label == "candidate" else state["expected_four_codegen"] if label == "packing_four" else None','state["expected_candidate_codegen"] if label == "candidate" else None')
if any(value in s for value in ('four_candidate','expected_four_codegen','packing_loader','warm_four','packing_four')):raise ValueError('Old dual-Triton role remains')
ast.parse(s);(DST/'runtime.py').write_text(s)
p=DST/'campaign.py';text=p.read_text();needle='    if not isinstance(record.get("compiled_artifacts"), dict)'
insert="    if code==0 and mode=='timing':\n        if {name:record.get('compiled_codegen',{}).get(name) for name in ('reset_m512','reset_m2048')}!=binding['timing']['pin']['reset_codegen']:\n            raise ValueError('Held-out reset codegen differs from fixed paired pilot')\n"
if 'Held-out reset codegen differs' not in text:p.write_text(text.replace(needle,insert+needle,1))
print('Unregistered C/four paired runtime source composed; native/pilot/report/parent qualification remain pending')
