"""Inventory the assigned Linux host only after the native campaign is complete.

This does not import Torch, compile, install packages or launch GPU work.
The nvidia-smi commands are device/idle-state queries, not experiments.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

NATIVE_CONTROLLER = "67a4f8a0fa05a1b6f03451c67e30b89bc9267831"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_completion(data, expected_sha, publication):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or sha(data) != expected_sha:
        raise ValueError("Native summary bytes differ from the reviewed receipt")
    if not re.fullmatch(r"[0-9a-f]{40}", publication):
        raise ValueError("An actual native data-publication commit is required")
    result = json.loads(data)
    expected = dict(state="complete", registered=True, timing_units=16,
                    registered_timing_units=16, qualification_units=4,
                    registered_qualification_units=4, complete_arm_sets=4,
                    registered_arm_sets=4, campaign_revision=NATIVE_CONTROLLER,
                    observation_profile="window_only")
    if any(type(result.get(k)) is not type(v) or result.get(k) != v
           for k, v in expected.items()):
        raise ValueError("Finish and review the registered native 16/4 campaign first")
    if result.get("missing_units") != [] or result.get("failed_units") != []:
        raise ValueError("Native campaign has missing or failed units")
    return dict(publication_commit=publication, summary_sha256=expected_sha,
                campaign_revision=NATIVE_CONTROLLER,
                publication_git_verified=False,
                proof_scope="Caller must run the native raw-data reporter --verify and compare these summary bytes with the actual published Git blob")


def command(arguments):
    path = shutil.which(arguments[0]) if not Path(arguments[0]).is_absolute() else arguments[0]
    if not path or not Path(path).is_file():
        return dict(arguments=arguments, available=False)
    try:
        result = subprocess.run([str(path), *arguments[1:]], capture_output=True,
                                timeout=15, check=False)
    except subprocess.TimeoutExpired:
        return dict(arguments=arguments, executable=str(path), available=True,
                    timeout_seconds=15, timed_out=True)
    def captured(data):
        return dict(bytes=len(data), sha256=sha(data), truncated=len(data) > 16384,
                    text=data[:16384].decode("utf-8", errors="replace"))
    return dict(arguments=arguments, executable=str(path), available=True,
                exit_code=result.returncode, stdout=captured(result.stdout),
                stderr=captured(result.stderr))


def collect(summary_data, expected_sha, publication, scratch):
    # Gate before host/device/tool queries. A reviewed complete snapshot is a
    # prerequisite; it is not a substitute for the separate GPU qualification.
    proof = verify_completion(summary_data, expected_sha, publication)
    if platform.system() != "Linux":
        raise ValueError("Run this inventory on the assigned Linux host")
    started = datetime.now(timezone.utc).isoformat()
    scratch = Path(scratch).resolve(strict=True)
    disk = shutil.disk_usage(scratch)
    names = ("python3", "uv", "cmake", "ninja", "gcc", "g++", "nvcc")
    tools = {name: command([name, "--version"]) for name in names}
    toolkits = set()
    for parent in (Path("/usr/local"), Path("/opt")):
        if parent.is_dir():
            toolkits.update(p for p in parent.glob("cuda*") if p.is_dir())
    if os.environ.get("CUDA_HOME"):
        toolkits.add(Path(os.environ["CUDA_HOME"]))
    toolkit_records = []
    for root in sorted(toolkits):
        record = dict(root=str(root), resolved=str(root.resolve()),
                      nvcc=command([str(root / "bin/nvcc"), "--version"]))
        version_file = root / "version.json"
        if version_file.is_file():
            raw = version_file.read_bytes()
            record["version_file"] = dict(sha256=sha(raw), bytes=len(raw),
                                          text=raw[:16384].decode(errors="replace"))
        toolkit_records.append(record)
    packages = {}
    for name in ("torch", "triton", "nvidia-cuda-runtime-cu12", "nvidia-cuda-nvcc-cu12",
                 "nvidia-cublas-cu12", "nvidia-cudnn-cu12"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[key] = value.strip()
    cgroup = {}
    for name in ("cpu.max", "cpuset.cpus.effective", "memory.max", "memory.high",
                 "memory.current", "memory.peak", "memory.events", "pids.max"):
        path = Path("/sys/fs/cgroup") / name
        try:
            cgroup[name] = path.read_text()[:4096].strip()
        except OSError:
            cgroup[name] = None
    gpu = command(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.used",
                   "--format=csv,noheader,nounits"])
    applications = command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                            "--format=csv,noheader,nounits"])
    return dict(schema="current-vllm-host-inventory-v1", status="inventory_only",
                started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                native_completion=proof, script_sha256=sha(Path(__file__).read_bytes()),
                platform=platform.platform(), libc=platform.libc_ver(),
                python=dict(executable=sys.executable, version=sys.version),
                cpu=dict(logical_count=os.cpu_count(), allowed=len(os.sched_getaffinity(0))),
                memory=memory, scratch=dict(path=str(scratch), total_bytes=disk.total,
                                           used_bytes=disk.used, free_bytes=disk.free),
                cgroup_root_observations=cgroup,
                cgroup_scope="Files at /sys/fs/cgroup in this shell namespace; verify mapping before interpreting effective task limits",
                current_environment_packages=packages, tools=tools, toolkits=toolkit_records,
                environment_controls_at_inventory={name: os.environ.get(name) for name in (
                    "CC", "CXX", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "CUDA_VISIBLE_DEVICES",
                    "CUDA_MODULE_LOADING", "CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_SCALE_LAUNCH_QUEUES",
                    "CUDA_CACHE_DISABLE", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                    "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "VLLM_BATCH_INVARIANT")},
                environment_observation_scope="This inventory shell at its timestamp; not evidence of earlier campaign environment variables",
                gpu_query=gpu, compute_application_query=applications,
                assigned_device_verified=False,
                capture_limit_scope="Command timeout is enforced; output text is truncated only after capture",
                torch_imported=False, installed_packages=False, compiled=False,
                launched_gpu_work=False, next_environment_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-summary", type=Path, required=True)
    parser.add_argument("--native-summary-sha256", required=True)
    parser.add_argument("--native-data-commit", required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/root/Data"))
    args = parser.parse_args()
    result = collect(args.native_summary.read_bytes(), args.native_summary_sha256,
                     args.native_data_commit, args.scratch)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
