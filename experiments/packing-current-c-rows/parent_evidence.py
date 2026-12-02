"""CPU-only completed-selection and preceding-lifecycle byte gates."""
import hashlib,json,re
from pathlib import Path
SELECTION=(('results/packing-row-factorial/summary.json','465f0c4ceb7a7e0a16ff537a3894c8ca58feff2f9eaee307db6ea3e4a62a69fa',144),('results/four-physical-c-buffer-pipeline/summary.json','d2839c9159676a515ac80a359a318aa62c6d0f324c209becb23a74bb64173eac',72))
PUBLICATION='f5df786e28811333adff3b43f7b125259b4055ab'
def check(root,metadata,*,read=None,published=None):
 root=Path(root).resolve()
 expected=[dict(path=name,sha256=digest,publication_revision=PUBLICATION,complete_required=True) for name,digest,_ in SELECTION]
 if metadata.get('completed_selection_evidence')!=expected:raise ValueError('Literal completed selection cohorts must be bound')
 active=metadata.get('preceding_active_study',{})
 if (active.get('path')!='results/packing-transition/summary.json' or active.get('complete_required') is not True or not re.fullmatch('[a-f0-9]{64}',str(active.get('sha256'))) or not re.fullmatch('[a-f0-9]{40}',str(active.get('publication_revision')))):
  raise ValueError('Completed preceding GPU cohort must be bound before activation')
 def local(name):
  relative=Path(name)
  if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe parent path')
  path=root/relative
  if not path.resolve().is_relative_to(root) or any(p.is_symlink() for p in (path,*path.parents) if p!=root):raise ValueError('Unsafe parent symlink')
  return path.read_bytes()
 reader=read if read is not None else local;result=[]
 for item,periods in [*(zip(expected,[144,72])),(active,144)]:
  raw=reader(item['path'])
  if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Parent summary bytes changed')
  if published is not None and published(item['publication_revision'],item['path'])!=raw:raise ValueError('Parent literal publication differs')
  s=json.loads(raw)
  if (s.get('dataset_state')!='complete' or s.get('registered') is not True or s.get('successful_timing_units')!=18 or s.get('observed_admitted_periods')!=periods):raise ValueError('Parent population is incomplete')
  inventory=s.get('inputs_sha256')
  if not isinstance(inventory,dict) or not inventory:raise ValueError('Parent retained inventory missing')
  for name,digest in inventory.items():
   relative=Path(name)
   if relative.is_absolute() or '..' in relative.parts or not re.fullmatch('[a-f0-9]{64}',str(digest)):raise ValueError('Unsafe parent inventory')
   if hashlib.sha256(reader(name)).hexdigest()!=digest:raise ValueError('Parent retained input changed')
  result.append(dict(path=item['path'],sha256=item['sha256'],closed_units=18,periods=periods,retained_inputs=len(inventory)))
 return result
