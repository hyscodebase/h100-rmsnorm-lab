import os,sys,json,subprocess,ctypes,base64
q=json.loads(base64.b64decode(sys.argv[1]));e={n:os.environ[n] for n in ('HOME','USER','LOGNAME','LANG','LC_ALL','TMPDIR') if n in os.environ};e.update(q)
probe="""import sys,os,json,subprocess,ctypes
ctypes.CDLL('libstdc++.so.6')
o=dict(scope='CPU environment only; Torch not imported',python=sys.executable,python_prefix=sys.prefix,git_lab_head=subprocess.check_output(['git','-C','/root/Data/h100-vllm034-cu126/lab','rev-parse','HEAD'],text=True).strip(),git_upstream_head=subprocess.check_output(['git','-C','/tmp/h100-vllm034-cu126/src/vllm','rev-parse','HEAD'],text=True).strip(),cc=subprocess.check_output([os.environ['CC'],'--version'],text=True).splitlines()[0],loaded_libstdcxx=sorted(set(line.split()[-1] for line in open('/proc/self/maps') if 'libstdc++' in line)),environment={n:os.environ[n] for n in EXPECTED},torch_imported='torch' in sys.modules,gpu_operator_calls=0)
assert o['python_prefix']=='/root/Data/h100-vllm034-cu126/env' and o['git_upstream_head']=='62d4bc3c7e33b1b6c906e233e6af2d3506c482ca' and not o['torch_imported']
assert o['loaded_libstdcxx'] and all(p.startswith('/root/Data/h100-vllm034-cu126/env/lib/') for p in o['loaded_libstdcxx'])
print(json.dumps(o,indent=2))
""".replace('EXPECTED',repr(list(q)))
r=subprocess.run(['/root/Data/h100-vllm034-cu126/env/bin/python','-c',probe],env=e,capture_output=True);sys.stdout.buffer.write(r.stdout);sys.stderr.buffer.write(r.stderr);raise SystemExit(r.returncode)
