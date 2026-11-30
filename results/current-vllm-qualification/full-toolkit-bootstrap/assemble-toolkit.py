"""Assemble unchanged official extracted CUDA development payloads; never run installers."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,shutil,hashlib,subprocess,stat
SOURCE=Path('/tmp/h100-vllm034-cu126/full-toolkit-extracted')
DEST=Path('/root/Data/h100-vllm034-cu126/cuda126-official-payload')
PROOF=Path('/root/Data/h100-vllm034-cu126/full-toolkit-bootstrap')
COMPONENTS=['cuda_nvcc','cuda_cudart','cuda_cccl','cuda_cuobjdump','cuda_cupti','cuda_cuxxfilt','cuda_nvdisasm','cuda_nvml_dev','cuda_nvprune','cuda_nvrtc','cuda_nvtx','cuda_profiler_api','cuda_sanitizer_api','cuda_opencl','libcublas','libcufft','libcufile','libcurand','libcusolver','libcusparse','libnpp','libnvfatbin','libnvjitlink','libnvjpeg']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def global_snapshot():
 result={}
 for n in ['/usr/local/cuda','/usr/local/cuda-12.6']:
  p=Path(n);result[n]={'exists':p.exists(),'lexists':os.path.lexists(p),'symlink':os.readlink(p) if p.is_symlink() else None}
 p=Path('/proc/driver/nvidia/version');result['loaded_driver_version']=p.read_text() if p.exists() else None
 return result
record={'scope':'Task-local assembly of byte-unchanged official CUDA development payloads; no NVIDIA installer or driver payload is executed','components':COMPONENTS,'source':str(SOURCE),'destination':str(DEST),'started_utc':datetime.now(timezone.utc).isoformat(),'status':'running','files':[],'global_before':global_snapshot(),'explicit_gpu_operator_calls':0}
assert SOURCE.is_dir() and not DEST.exists() and not os.path.lexists(DEST)
DEST.mkdir()
def copy(src,dst,component):
 assert dst.resolve(strict=False).is_relative_to(DEST.resolve()),str(dst)
 if src.is_symlink():
  target=os.readlink(src);assert not os.path.isabs(target),(src,target)
  assert (dst.parent/target).resolve(strict=False).is_relative_to(DEST.resolve()),(src,target)
  if os.path.lexists(dst):assert dst.is_symlink() and os.readlink(dst)==target,(src,dst)
  else:dst.symlink_to(target)
  record['files'].append(dict(component=component,path=str(dst.relative_to(DEST)),kind='symlink',target=target))
 elif src.is_dir():
  dst.mkdir(parents=True,exist_ok=True)
  for p in sorted(src.iterdir()):copy(p,dst/p.name,component)
 elif src.is_file():
  digest=sha(src)
  if os.path.lexists(dst):assert dst.is_file() and not dst.is_symlink() and sha(dst)==digest,(src,dst,'nonidentical collision')
  else:shutil.copy2(src,dst)
  assert sha(dst)==digest
  record['files'].append(dict(component=component,path=str(dst.relative_to(DEST)),kind='regular',size_bytes=src.stat().st_size,sha256=digest,mode=oct(stat.S_IMODE(src.stat().st_mode))))
 else:raise ValueError('Unsupported payload object: '+str(src))
try:
 for name in COMPONENTS:
  assert (SOURCE/name).is_dir()
  for p in sorted((SOURCE/name).iterdir()):copy(p,DEST/p.name,name)
 for name in ['version.json','EULA.txt']:copy(SOURCE/name,DEST/name,'official-root-metadata')
 for name in ['include/cuda_runtime.h','include/cublas_v2.h','include/cub/version.cuh','bin/nvcc','lib64/stubs/libcuda.so']:assert (DEST/name).exists(),name
 versions={}
 for name in ['nvcc','cuobjdump']:
  r=subprocess.run([str(DEST/'bin'/name),'--version'],capture_output=True,text=True,timeout=15,check=True);versions[name]=dict(stdout=r.stdout,stderr=r.stderr)
 record['versions']=versions;record['global_after']=global_snapshot();assert record['global_before']==record['global_after']
 record['status']='passed'
except BaseException as e:
 record['status']='failed';record['error']=str(type(e).__name__)+': '+str(e)
 raise
finally:
 record['finished_utc']=datetime.now(timezone.utc).isoformat();(PROOF/'assembly.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2));print('Preserved payload entries',len(record['files']))
