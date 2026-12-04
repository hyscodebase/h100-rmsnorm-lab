#!/usr/bin/env bash
set -euo pipefail
if (( $# != 4 )); then
    printf 'Usage: %s ARTIFACT_DIR PYTHON_EXECUTABLE UV_EXECUTABLE CACHE_DIR\n' "$0" >&2
    exit 2
fi
root=$1
python=$2
uv=$3
cache=$4
runtime="$cache/venv"
wheel="vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl"
deb="cuda-compat-13-0_580.65.06-0ubuntu1_amd64.deb"
mkdir -p "$root" "$cache"
download() {
    local name=$1 url=$2 checksum=$3
    if ! printf '%s  %s\n' "$checksum" "$cache/$name" | sha256sum -c --status; then
        curl -fsSL --retry 2 --connect-timeout 20 --max-time 1000 "$url" -o "$cache/$name.partial"
        printf '%s  %s\n' "$checksum" "$cache/$name.partial" | sha256sum -c
        mv "$cache/$name.partial" "$cache/$name"
    fi
}
download "$wheel" "https://files.pythonhosted.org/packages/0b/2c/55f3b76ceadbfc6d515f16b1c17e2e69136c8e54d47be2a94b9f7326f9bb/$wheel" 79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2
download "$deb" "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/$deb" 11a067e09aeb3d16b025c77225d26493857926edc17104dc1bdcfa63f9293e48
dpkg-deb -x "$cache/$deb" "$cache/compat"
if [[ ! -x "$runtime/bin/python" ]]; then
    "$uv" venv --python "$python" "$runtime"
fi
"$uv" pip install --python "$runtime/bin/python" --torch-backend cu130 "$cache/$wheel"
"$uv" pip freeze --python "$runtime/bin/python" > "$root/runtime.freeze.txt"
"$runtime/bin/python" -c 'import torch,vllm; from vllm import LLM; print(vllm.__version__,torch.__version__,torch.version.cuda,torch.cuda.is_initialized())' > "$root/runtime-import.txt"
sha256sum "$cache/$wheel" "$cache/$deb" > "$root/runtime-download.sha256"
printf '%s\n' "$runtime/bin/python" > "$root/python.path"
printf '%s\n' "$cache/compat/usr/local/cuda-13.0/compat" > "$root/compat.path"
date -u +%FT%TZ > "$root/runtime.ready"
