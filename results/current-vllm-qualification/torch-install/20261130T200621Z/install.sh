set -euo pipefail
TASK_BASE=/root/Data/h100-vllm034-cu126
TASK_PY="$TASK_BASE/env/bin/python"
cd "$TASK_BASE/bootstrap"
[ -e "$TASK_BASE/env/conda-meta/history" ]
"$TASK_PY" --version
"$TASK_PY" -m pip --isolated --disable-pip-version-check install --no-input --report pip-torch-report.json torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126 > pip-torch.log 2> pip-torch.stderr
"$TASK_PY" -m pip --isolated --disable-pip-version-check install --no-input --report pip-build-report.json --index-url https://pypi.org/simple -r "$TASK_BASE/src/vllm/requirements/build/cuda.txt" > pip-build.log 2> pip-build.stderr
"$TASK_PY" -m pip --isolated freeze --all > pip-freeze.txt
"$TASK_PY" -m pip --isolated inspect > pip-inspect.json
"$TASK_PY" - <<'PY_META'
import torch, sys, importlib.metadata, json
from pathlib import Path
assert torch.__version__ == '2.14.0+cu126' and torch.version.cuda == '12.6'
o=dict(python=sys.version,python_executable=sys.executable,torch=torch.__version__,torch_cuda=torch.version.cuda,triton=importlib.metadata.version('triton'),torch_cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI,torch_cmake_prefix=torch.utils.cmake_prefix_path,torch_imported=True,cuda_initialized=torch.cuda.is_initialized(),gpu_operator_work=False)
Path('new-environment-import.json').write_text(json.dumps(o,indent=2)+'\n'); print(json.dumps(o,indent=2))
PY_META
