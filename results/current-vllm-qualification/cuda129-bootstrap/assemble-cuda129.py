"""Build a task-local CUDA12.9 development prefix from publisher-hashed NVIDIA archives."""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,hashlib,json,tarfile,os,shutil,stat
BASE=Path('/root/Data/h100-vllm034-cu126')
PROOF=BASE/'cuda129-bootstrap';CACHE=PROOF/'archives';SRC=Path('/tmp/h100-vllm034-cu126/cuda129-redist');DEST=BASE/'cuda129-official-payload'
MANIFEST=BASE/'full-toolkit-bootstrap/redistrib_12.9.1.json'
WANTED=['cuda_nvcc','cuda_cudart','cuda_cccl','cuda_cuobjdump','cuda_cupti','cuda_cuxxfilt','cuda_nvdisasm','cuda_nvml_dev','cuda_nvprune','cuda_nvrtc','cuda_nvtx','cuda_profiler_api','cuda_sanitizer_api','cuda_opencl','libcublas','libcufft','libcufile','libcurand','libcusolver','libcusparse','libnpp','libnvfatbin','libnvjitlink','libnvjpeg']
REQUIRED={'cuda_nvcc','cuda_cudart','cuda_cccl','cuda_cuobjdump','cuda_nvrtc','libcublas','libcurand','libcusolver','libcusparse'}
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def snapshots():
 r={}
 for s in ['/usr/local/cuda','/usr/local/cuda-12.6','/usr/local/cuda-12.9']:
  p=Path(s);r[s]=dict(lexists=os.path.lexists(p),link=os.readlink(p) if p.is_symlink() else None)
 p=Path('/proc/driver/nvidia/version');r['loaded_driver_version']=p.read_text() if p.exists() else None
 return r
assert MANIFEST.is_file() and not PROOF.exists() and not DEST.exists() and not SRC.exists()
PROOF.mkdir();CACHE.mkdir();SRC.mkdir(parents=True);shutil.copy2(MANIFEST,PROOF/MANIFEST.name)
manifest=json.loads(MANIFEST.read_text());assert manifest['release_label']=='12.9.1'
selected=[n for n in WANTED if n in manifest and 'linux-x86_64' in manifest[n]];assert REQUIRED <= set(selected)
record=dict(scope='Official NVIDIA redistribution SHA256-verified unchanged development components; no driver/installer execution',started_utc=now(),status='running',manifest_sha256=sha(MANIFEST),manifest_url='https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json',components=selected,omitted_requested_components=sorted(set(WANTED)-set(selected)),destination=str(DEST),global_before=snapshots(),downloads=[],files=[],explicit_gpu_operator_calls=0)
def save():
 p=PROOF/'assembly.json';tmp=PROOF/'assembly.tmp';tmp.write_text(json.dumps(record,indent=2)+'\n');os.replace(tmp,p)
def fetch(name):
 spec=manifest[name]['linux-x86_64'];rel=PurePosixPath(spec['relative_path']);assert not rel.is_absolute() and '..' not in rel.parts
 assert rel.suffixes[-2:]==['.tar','.xz']
 url='https://developer.download.nvidia.com/compute/cuda/redist/'+str(rel);archive=CACHE/rel.name
 with (PROOF/(name+'.fetch.stdout')).open('wb') as out,(PROOF/(name+'.fetch.stderr')).open('wb') as err:
  subprocess.run(['curl','--fail','--location','--retry','2','--connect-timeout','15','--max-time','600',url,'-o',str(archive)],stdout=out,stderr=err,check=True,timeout=660)
 assert archive.stat().st_size==int(spec['size']) and sha(archive)==spec['sha256'],name
 parent=SRC/name;parent.mkdir();expected=rel.name[:-len('.tar.xz')]
 with tarfile.open(archive) as t:
  members=t.getmembers();assert all(PurePosixPath(m.name).parts[0]==expected for m in members)
  t.extractall(parent,filter='data')
 return dict(component=name,version=manifest[name]['version'],url=url,publisher_sha256=spec['sha256'],actual_sha256=sha(archive),size_bytes=archive.stat().st_size,source=str(parent/expected))
def copy(src,dst,name):
 assert dst.resolve(strict=False).is_relative_to(DEST.resolve()),str(dst)
 if src.is_symlink():
  target=os.readlink(src);assert not os.path.isabs(target) and (dst.parent/target).resolve(strict=False).is_relative_to(DEST.resolve()),(src,target)
  if os.path.lexists(dst):assert dst.is_symlink() and os.readlink(dst)==target
  else:dst.symlink_to(target)
  record['files'].append(dict(component=name,path=str(dst.relative_to(DEST)),kind='symlink',target=target))
 elif src.is_dir():
  dst.mkdir(parents=True,exist_ok=True)
  for p in sorted(src.iterdir()):copy(p,dst/p.name,name)
 elif src.is_file():
  digest=sha(src)
  if os.path.lexists(dst):assert not dst.is_symlink() and dst.is_file() and sha(dst)==digest,(src,dst,'collision')
  else:shutil.copy2(src,dst)
  assert sha(dst)==digest
  record['files'].append(dict(component=name,path=str(dst.relative_to(DEST)),kind='regular',size_bytes=src.stat().st_size,sha256=digest,mode=oct(stat.S_IMODE(src.stat().st_mode))))
 else:raise ValueError('Unsupported payload object '+str(src))
try:
 save();print('Publisher-hashed archives',len(selected),'bytes',sum(int(manifest[n]['linux-x86_64']['size']) for n in selected),flush=True)
 with ThreadPoolExecutor(max_workers=4) as pool:
  for f in as_completed([pool.submit(fetch,n) for n in selected]):
   q=f.result();record['downloads'].append(q);save();print('Verified',q['component'],q['version'],flush=True)
 DEST.mkdir()
 for n in selected:
  source=Path(next(q['source'] for q in record['downloads'] if q['component']==n))
  for p in sorted(source.iterdir()):
   # Component licenses/version records retain their own namespace; only functional directories are merged.
   dst=DEST/p.name if p.is_dir() or p.is_symlink() else DEST/'component-metadata'/n/p.name
   dst.parent.mkdir(parents=True,exist_ok=True);copy(p,dst,n)
 shutil.copy2(MANIFEST,DEST/MANIFEST.name)
 for n in ['include/cuda_runtime.h','include/cublas_v2.h','include/cub/version.cuh','bin/nvcc']:assert (DEST/n).exists(),n
 record['versions']={}
 for n in ['nvcc','cuobjdump']:
  r=subprocess.run([str(DEST/'bin'/n),'--version'],capture_output=True,text=True,timeout=15,check=True);record['versions'][n]=dict(stdout=r.stdout,stderr=r.stderr)
 assert 'release 12.9' in record['versions']['nvcc']['stdout']
 record['global_after']=snapshots();assert record['global_after']==record['global_before'];record['status']='passed'
except BaseException as e:
 record['status']='failed';record['error']=str(type(e).__name__)+': '+str(e);raise
finally:
 record['finished_utc']=now();save()
print('Assembly',record['status'],'entries',len(record['files']),flush=True)
