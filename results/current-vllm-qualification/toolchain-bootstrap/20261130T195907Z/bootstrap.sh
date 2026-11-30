set -euo pipefail
TASK_BASE=/root/Data/h100-vllm034-cu126
TASK_ENV="$TASK_BASE/env"
mkdir -p "$TASK_BASE/bootstrap"
cd "$TASK_BASE/bootstrap"
exec 9>"${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock"
flock -n 9 || { echo 'Shared GPU study lock occupied'; exit 71; }
cat /etc/os-release > os-release.txt
getconf GNU_LIBC_VERSION > glibc.txt
nvidia-smi --query-gpu=name,uuid,driver_version,memory.used,utilization.gpu --format=csv,noheader > gpu-before.txt
curl --fail --location --retry 3 --connect-timeout 15 --max-time 180 'https://github.com/mamba-org/micromamba-releases/releases/download/2.9.0-0/micromamba-linux-64' -o micromamba.download
printf '%s  %s\n' '366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3' micromamba.download | sha256sum --check
mv micromamba.download micromamba
chmod 755 micromamba
./micromamba --version
./micromamba --version > micromamba-version.txt
[ ! -e "$TASK_ENV/conda-meta/history" ] || { echo 'Existing target environment; refusing create'; exit 72; }
export MAMBA_ROOT_PREFIX="$TASK_BASE/mamba-root"
./micromamba create --dry-run --json -p "$TASK_ENV" -c conda-forge -c nvidia/label/cuda-12.6.3 --strict-channel-priority python=3.12 pip cmake ninja gcc_linux-64=13.4.0 gxx_linux-64=13.4.0 'nvidia/label/cuda-12.6.3::cuda-toolkit=12.6.3' > solve.json 2> solve.stderr
sha256sum os-release.txt glibc.txt gpu-before.txt micromamba micromamba-version.txt solve.json solve.stderr > SHA256SUMS
cat solve.json
