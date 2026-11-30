#!/usr/bin/env python3
"""Run one bounded direct-CMake phase for the pinned upstream vLLM extension.

This wrapper does not import Torch, load the extension, inspect a GPU, install
packages, or collect performance data. CMake's project configuration imports
Torch to discover its CMake and CUDA settings. The build is an engineering
artifact qualification only, not evidence of operator correctness or speed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time


UPSTREAM_REVISION = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
UPSTREAM_TARGET = "_C_stable_libtorch"
ARCH = "9.0"
MAX_MEMORY_BYTES = 200 * 1024**3
MIN_FREE_DISK_BYTES = 100 * 1024**3
SAMPLE_SECONDS = 5
CLEANUP_GRACE_SECONDS = 30
TIMEOUTS = {"configure": 900, "build": 3600, "install": 180}
ALLOWED_ENV = (
    "PATH", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH",
    "CC", "CXX", "CUDA_HOME", "CUDACXX", "CUDAHOSTCXX",
    "TORCH_CUDA_ARCH_LIST", "CUDA_VISIBLE_DEVICES",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def find_existing_parent(path):
    path = Path(path).absolute()
    while not path.exists():
        path = path.parent
    return path


def read_cgroup_memory():
    observations = []
    try:
        relative = None
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, candidate = line.split(":", 2)
            if hierarchy == "0" and not controllers:
                relative = candidate.lstrip("/")
                break
        if relative is not None:
            leaf = Path("/sys/fs/cgroup") / relative
            current = leaf
            while current == Path("/sys/fs/cgroup") or current == leaf or Path("/sys/fs/cgroup") in current.parents:
                path = current / "memory.current"
                try:
                    observations.append({"path": str(path),
                                        "bytes": int(path.read_text().strip())})
                except (OSError, ValueError):
                    observations.append({"path": str(path), "bytes": None})
                if current == Path("/sys/fs/cgroup"):
                    break
                current = current.parent
    except (OSError, ValueError):
        pass
    if not observations:
        for path in (Path("/sys/fs/cgroup/memory.current"),
                     Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")):
            try:
                observations.append({"path": str(path),
                                    "bytes": int(path.read_text().strip())})
                break
            except (OSError, ValueError):
                continue
    observed = [item["bytes"] for item in observations if item["bytes"] is not None]
    return {"observations": observations, "guard_bytes": max(observed) if observed else None,
            "guard_rule": "maximum visible memory.current across current cgroup and ancestors"}


def compiler_paths(primary, cuda):
    gcc_candidates = (primary / "bin/x86_64-conda-linux-gnu-g++", primary / "bin/g++")
    gcc = next((p for p in gcc_candidates if p.is_file()), None)
    nvcc = cuda / "bin/nvcc"
    cmake = next((p for p in (primary / "bin/cmake",) if p.is_file()), None)
    ninja = next((p for p in (primary / "bin/ninja",) if p.is_file()), None)
    if cmake is None:
        cmake = shutil.which("cmake")
    if ninja is None:
        ninja = shutil.which("ninja")
    python = primary / "bin/python"
    missing = [str(p) for p in (gcc, nvcc, python) if p is None or not p.is_file()]
    if not cmake:
        missing.append("cmake (PATH)")
    if not ninja:
        missing.append("ninja (PATH)")
    if missing:
        raise ValueError("Required build tools are missing: " + ", ".join(missing))
    cc_candidates = (gcc.with_name(gcc.name.replace("g++", "gcc")), primary / "bin/gcc")
    cc = next((p for p in cc_candidates if p.is_file()), None)
    if cc is None:
        raise ValueError("Primary environment must provide its matching GCC C compiler")
    return {"gcc": gcc.resolve(), "cc": cc.resolve(), "nvcc": nvcc.resolve(), "python": python.resolve(),
            "cmake": Path(cmake).resolve(), "ninja": Path(ninja).resolve()}


def safe_environment(primary, cuda, source, compilers):
    snapshot = {name: os.environ[name] for name in ALLOWED_ENV if name in os.environ}
    path_parts = [str(primary / "bin"), str(cuda / "bin")]
    path_parts.extend(os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep))
    env = {name: value for name, value in snapshot.items() if name != "PATH"}
    env.update({
        "PATH": os.pathsep.join(dict.fromkeys(path_parts)),
        "CC": str(compilers["cc"]),
        "CXX": str(compilers["gcc"]),
        "CUDACXX": str(compilers["nvcc"]),
        "CUDAHOSTCXX": str(compilers["gcc"]),
        "CUDA_HOME": str(cuda),
        "TORCH_CUDA_ARCH_LIST": ARCH,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": str(source),
    })
    return snapshot, env


def cuda_layout(cuda, primary):
    """Resolve split host/target tree used by vLLM and Torch's CUDA finders."""
    target = cuda / "targets/x86_64-linux"
    if (cuda / "include/cuda_runtime.h").is_file():
        legacy_root = cuda
    elif (target / "include/cuda_runtime.h").is_file():
        legacy_root = target
    else:
        raise ValueError("CUDA prefix contains no cuda_runtime.h under include/ or targets/x86_64-linux/include/")
    nvcc = cuda / "bin/nvcc"
    if not nvcc.is_file():
        raise ValueError(f"CUDA prefix is missing NVCC: {nvcc}")
    primary_site = primary / "lib/python3.12/site-packages"
    pip_nvidia = primary_site / "nvidia"
    pip_include = sorted(str(p.resolve()) for p in pip_nvidia.glob("*/include") if p.is_dir())
    pip_libraries = sorted(str(p.resolve()) for p in pip_nvidia.glob("*/lib") if p.is_dir())
    include_dirs = [str((legacy_root / "include").resolve()), *pip_include]
    library_dirs = [str(p.resolve()) for p in (
        legacy_root / "lib", legacy_root / "lib64", legacy_root / "lib/stubs") if p.is_dir()]
    library_dirs.extend(pip_libraries)
    return {"prefix": str(cuda), "nvcc": str(nvcc.resolve()),
            "legacy_findcuda_root": str(legacy_root.resolve()),
            "header_dirs": include_dirs, "library_dirs": list(dict.fromkeys(library_dirs)),
            "torch_cudatoolkit_include_override": str((legacy_root / "include").resolve()),
            "layout": "split-target" if legacy_root == target else "flat"}


def phase_command(phase, source, build, primary, cuda, compilers, layout):
    if phase == "configure":
        install_prefix = primary / "lib/python3.12/site-packages"
        return [str(compilers["cmake"]), "-S", str(source), "-B", str(build), "-G", "Ninja",
                f"-DVLLM_PYTHON_EXECUTABLE={compilers['python']}",
                f"-DCMAKE_CXX_COMPILER={compilers['gcc']}",
                f"-DCMAKE_CUDA_HOST_COMPILER={compilers['gcc']}",
                f"-DCMAKE_CUDA_COMPILER={compilers['nvcc']}",
                f"-DCUDA_NVCC_EXECUTABLE={layout['nvcc']}",
                f"-DCUDA_TOOLKIT_ROOT_DIR={layout['legacy_findcuda_root']}",
                f"-DCUDAToolkit_ROOT={layout['legacy_findcuda_root']}",
                f"-DCUDAToolkit_INCLUDE_DIR={layout['torch_cudatoolkit_include_override']}",
                f"-DCMAKE_INCLUDE_PATH={';'.join(layout['header_dirs'])}",
                f"-DCMAKE_LIBRARY_PATH={';'.join(layout['library_dirs'])}",
                f"-DCMAKE_INSTALL_PREFIX={install_prefix}",
                "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DNVCC_THREADS=1"]
    if phase == "build":
        return [str(compilers["cmake"]), "--build", str(build), "--target", UPSTREAM_TARGET,
                "--parallel", "8"]
    return [str(compilers["cmake"]), "--install", str(build), "--component", UPSTREAM_TARGET]


def git_source_identity(source, env):
    def git(*args):
        result = subprocess.run(["git", "-C", str(source), *args], env=env,
                                capture_output=True, timeout=15, check=False)
        return result.returncode, result.stdout.decode(errors="replace").strip(), \
            result.stderr.decode(errors="replace")[:4000]
    rc, revision, error = git("rev-parse", "HEAD")
    if rc != 0:
        raise ValueError(f"Cannot read source Git revision: {error}")
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Source revision {revision} does not match pinned {UPSTREAM_REVISION}")
    rc, status, error = git("status", "--porcelain", "--untracked-files=all")
    if rc != 0:
        raise ValueError(f"Cannot read source Git status: {error}")
    return {"revision": revision, "status_porcelain": status,
            "clean": not bool(status), "status_scope": "Git porcelain including untracked files"}


def probe_tool_versions(compilers, env):
    probes = {
        "gcc": [str(compilers["gcc"]), "--version"],
        "nvcc": [str(compilers["nvcc"]), "--version"],
        "python": [str(compilers["python"]), "--version"],
        "cmake": [str(compilers["cmake"]), "--version"],
        "ninja": [str(compilers["ninja"]), "--version"],
    }
    result = {}
    for name, command in probes.items():
        try:
            completed = subprocess.run(command, env=env, capture_output=True,
                                       timeout=15, check=False)
            result[name] = {"command": command, "return_code": completed.returncode,
                            "stdout": completed.stdout[:8192].decode(errors="replace"),
                            "stderr": completed.stderr[:8192].decode(errors="replace")}
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"Could not capture {name} version: {type(exc).__name__}: {exc}")
    if result["gcc"]["return_code"] != 0 or "13." not in result["gcc"]["stdout"]:
        raise ValueError("Primary C++ compiler does not identify as GCC 13; see tool probe output")
    if result["python"]["return_code"] != 0 or "Python 3.12" not in (
            result["python"]["stdout"] + result["python"]["stderr"]):
        raise ValueError("Primary Python executable is not Python 3.12")
    nvcc_text = result["nvcc"]["stdout"] + result["nvcc"]["stderr"]
    if result["nvcc"]["return_code"] != 0 or "release 12.9," not in nvcc_text:
        raise ValueError("Secondary CUDA compiler does not identify as CUDA 12.9")
    return result


def file_identity(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file, got: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {"path": str(path), "size_bytes": size, "sha256": digest.hexdigest()}


def capture_build_extension(build):
    matches = []
    for path in Path(build).rglob("*"):
        if path.name.startswith(UPSTREAM_TARGET) and path.name.endswith(".so"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                with path.open("rb") as stream:
                    is_elf = stream.read(4) == b"\x7fELF"
            except OSError:
                is_elf = False
            if is_elf:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one regular ELF {UPSTREAM_TARGET} shared object in build tree; found {len(matches)}")
    return file_identity(matches[0])


def verify_log(path, expected, label):
    if not isinstance(expected, dict) or expected.get("path") != str(path):
        raise ValueError(f"Prior {label} log path does not match expected proof path")
    actual = file_identity(path)
    if actual["size_bytes"] != expected.get("bytes") or actual["sha256"] != expected.get("sha256"):
        raise ValueError(f"Prior {label} log bytes differ from its receipt")


def ensure_phase_inputs(phase, build, proof_dir, source, context):
    receipt = proof_dir / f"{phase}.json"
    stdout = proof_dir / f"{phase}.stdout.log"
    stderr = proof_dir / f"{phase}.stderr.log"
    for path in (receipt, stdout, stderr):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to overwrite existing phase artifact: {path}")
    if phase == "configure":
        if build.exists() and (not build.is_dir() or any(build.iterdir())):
            raise ValueError("Configure requires a fresh, empty out-of-tree build directory")
        if source == build or source in build.parents or build in source.parents:
            raise ValueError("Source and out-of-tree build directory must be disjoint")
    else:
        prior = "configure" if phase == "build" else "build"
        prior_path = proof_dir / f"{prior}.json"
        if not prior_path.is_file():
            raise ValueError(f"{phase} requires a prior successful {prior} receipt")
        prior_bytes = prior_path.read_bytes()
        prior_data = json.loads(prior_bytes)
        required = {
            "schema": "current-vllm-direct-build-phase-v1", "phase": prior,
            "status": "success", "return_code": 0, "timed_out": False,
            "resource_aborted": None, "interrupted_signal": None,
            "source_path": str(source), "build_path": str(build),
            "source": context["source_identity"],
            "tool_paths": context["tool_paths"], "tool_versions": context["tool_versions"],
            "effective_build_environment": context["child_env"],
            "cuda_layout": context["cuda_layout"],
        }
        for key, expected in required.items():
            if prior_data.get(key) != expected:
                raise ValueError(f"Prior {prior} receipt field {key!r} does not match this phase")
        if not context["source_identity"].get("clean"):
            raise ValueError("Build/install requires a clean pinned source checkout")
        expected_command = phase_command(prior, source, build, context["primary"],
                                         context["cuda"], context["compilers"],
                                         context["cuda_layout"])
        if prior_data.get("command") != expected_command:
            raise ValueError(f"Prior {prior} command differs from the expected pinned command")
        if prior_data.get("wrapper_error") is not None:
            raise ValueError(f"Prior {prior} receipt records a wrapper error")
        for label, field in (("stdout", "stdout"), ("stderr", "stderr")):
            verify_log(proof_dir / f"{prior}.{label}.log", prior_data.get(field), label)
        if phase == "build" and not (build / "build.ninja").is_file():
            raise ValueError("Build requires CMake's generated build.ninja")
        if phase == "install":
            artifact = prior_data.get("built_extension")
            if not isinstance(artifact, dict):
                raise ValueError("Install requires a verified built_extension in the build receipt")
            artifact_path = Path(artifact.get("path", ""))
            try:
                artifact_path.resolve(strict=True).relative_to(build.resolve(strict=True))
            except (OSError, ValueError):
                raise ValueError("Built extension path is outside the expected build tree")
            if file_identity(artifact_path) != artifact:
                raise ValueError("Built extension bytes changed since the successful build receipt")
        context["prior_receipt"] = {"phase": prior, "path": str(prior_path),
                                     "sha256": sha256(prior_bytes), "bytes": len(prior_bytes)}
    return receipt, stdout, stderr


def execute(command, env, build, proof_dir, timeout_seconds, paths):
    phase = paths["phase"]
    receipt_path, stdout_path, stderr_path = paths["artifacts"]
    proof_dir.mkdir(parents=True, exist_ok=True)
    build.parent.mkdir(parents=True, exist_ok=True)
    if phase == "configure":
        build.mkdir(parents=True, exist_ok=True)
    start_monotonic = time.monotonic()
    receipt = {
        "schema": "current-vllm-direct-build-phase-v1", "phase": phase,
        "status": "running", "started_utc": utc_now(), "finished_utc": None,
        "timeout_seconds": timeout_seconds, "cleanup_grace_seconds": CLEANUP_GRACE_SECONDS,
        "command": command, "return_code": None, "timed_out": False,
        "resource_aborted": None, "interrupted_signal": None,
        "source_path": str(paths["source"]), "build_path": str(build),
        "prior_receipt": paths.get("prior_receipt"),
        "source": paths["source_identity"], "environment_allowlist": paths["environment_snapshot"],
        "effective_build_environment": paths["child_env"],
        "tool_paths": paths["tool_paths"], "tool_versions": paths["tool_versions"],
        "cuda_layout": paths["cuda_layout"],
        "resource_samples": [],
        "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
        "torch_imported_by_wrapper": False, "gpu_inspected_by_wrapper": False,
        "packages_installed_by_wrapper": False, "performance_data_collected": False,
        "scope": "CMake config itself imports Torch; this is build engineering evidence only",
    }
    atomic_json(receipt_path, receipt)
    old_handlers = {}
    signal_state = {"number": None}
    def on_signal(number, frame):
        signal_state["number"] = number
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        old_handlers[number] = signal.signal(number, on_signal)
    process = None
    stdout_stream = open(stdout_path, "xb", buffering=0)
    stderr_stream = open(stderr_path, "xb", buffering=0)
    try:
        process = subprocess.Popen(command, cwd=paths["source"], env=paths["child_env"],
                                   stdout=stdout_stream, stderr=stderr_stream,
                                   start_new_session=True, close_fds=True)
        deadline = start_monotonic + timeout_seconds
        next_sample = 0.0
        while process.poll() is None:
            elapsed = time.monotonic() - start_monotonic
            if signal_state["number"] is not None:
                receipt["interrupted_signal"] = signal_state["number"]
                receipt["status"] = "interrupted"
                break
            if time.monotonic() >= deadline:
                receipt["timed_out"] = True
                receipt["status"] = "timeout"
                break
            if elapsed >= next_sample:
                disk_path = find_existing_parent(build)
                disk = shutil.disk_usage(disk_path)
                memory = read_cgroup_memory()
                sample = {"elapsed_seconds": round(elapsed, 3),
                          "disk_path": str(disk_path), "disk_free_bytes": disk.free,
                          "cgroup_memory": memory}
                receipt["resource_samples"].append(sample)
                if memory["guard_bytes"] is not None and memory["guard_bytes"] > MAX_MEMORY_BYTES:
                    receipt["resource_aborted"] = "cgroup memory exceeded 200 GiB"
                    receipt["status"] = "resource_aborted"
                    break
                if disk.free < MIN_FREE_DISK_BYTES:
                    receipt["resource_aborted"] = "free disk fell below 100 GiB"
                    receipt["status"] = "resource_aborted"
                    break
                atomic_json(receipt_path, receipt)
                next_sample += SAMPLE_SECONDS
            time.sleep(0.2)
        if receipt["status"] != "running" and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=CLEANUP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        receipt["return_code"] = process.wait()
        if receipt["status"] == "running":
            receipt["status"] = "success" if receipt["return_code"] == 0 else "failed"
        if receipt["status"] == "success" and phase == "build":
            try:
                receipt["built_extension"] = capture_build_extension(build)
            except (OSError, ValueError) as exc:
                receipt["status"] = "artifact_gate_failed"
                receipt["artifact_gate_error"] = f"{type(exc).__name__}: {exc}"
        if receipt["status"] == "success" and phase == "install":
            expected = paths["prior_build_extension"]
            try:
                observed = file_identity(expected["path"])
                unchanged = observed == expected
            except (OSError, ValueError) as exc:
                observed = {"error": f"{type(exc).__name__}: {exc}"}
                unchanged = False
            receipt["built_extension_after_install"] = observed
            receipt["built_extension_unchanged_after_install"] = unchanged
            if not unchanged:
                receipt["status"] = "artifact_changed_during_install"
        receipt["finished_utc"] = utc_now()
        receipt["elapsed_seconds"] = round(time.monotonic() - start_monotonic, 3)
    except BaseException as exc:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=CLEANUP_GRACE_SECONDS)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        receipt.update(status="wrapper_error", finished_utc=utc_now(),
                       return_code=None if process is None else process.poll(),
                       wrapper_error=f"{type(exc).__name__}: {exc}",
                       elapsed_seconds=round(time.monotonic() - start_monotonic, 3))
    finally:
        stdout_stream.close()
        stderr_stream.close()
        for number, handler in old_handlers.items():
            signal.signal(number, handler)
    for key, path in (("stdout", stdout_path), ("stderr", stderr_path)):
        try:
            data = path.read_bytes()
            receipt[key] = {"path": str(path), "bytes": len(data), "sha256": sha256(data)}
        except OSError as exc:
            receipt[key] = {"path": str(path), "missing": True,
                            "read_error": f"{type(exc).__name__}: {exc}"}
    atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-prefix", type=Path, required=True)
    parser.add_argument("--cuda-prefix", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--proof-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=tuple(TIMEOUTS), required=True)
    parser.add_argument("--run", action="store_true",
                        help="execute the exact command; without this flag, print a plan only")
    args = parser.parse_args()
    primary, cuda = args.primary_prefix.resolve(strict=True), args.cuda_prefix.resolve(strict=True)
    source = args.source.resolve(strict=True)
    layout = cuda_layout(cuda, primary)
    build = args.build_dir.resolve(strict=False)
    proof_dir = args.proof_dir.resolve(strict=False)
    if not source.is_dir() or not primary.is_dir() or not cuda.is_dir():
        parser.error("prefixes and source must be directories")
    if source == build or source in build.parents or build in source.parents:
        parser.error("source and build paths must be disjoint")
    compilers = compiler_paths(primary, cuda)
    environment_snapshot, child_env = safe_environment(primary, cuda, source, compilers)
    tool_versions = probe_tool_versions(compilers, child_env)
    identity = git_source_identity(source, child_env)
    if args.phase == "configure" and not identity["clean"]:
        parser.error("Configure requires a clean pinned upstream source checkout")
    command = phase_command(args.phase, source, build, primary, cuda, compilers, layout)
    context = {"primary": primary, "cuda": cuda, "compilers": compilers,
               "source_identity": identity, "tool_paths": {k: str(v) for k, v in compilers.items()},
               "tool_versions": tool_versions, "cuda_layout": layout,
               "child_env": child_env}
    artifacts = ensure_phase_inputs(args.phase, build, proof_dir, source, context)
    print(json.dumps({"mode": "execute" if args.run else "plan_only", "phase": args.phase,
                      "command": command, "source": identity, "tool_paths": {
                          k: str(v) for k, v in compilers.items()},
                      "tool_versions": tool_versions,
                      "cuda_layout": layout,
                      "environment_allowlist": environment_snapshot,
                      "artifact_paths": [str(p) for p in artifacts],
                      "limits": {"timeout_seconds": TIMEOUTS[args.phase],
                                 "memory_abort_bytes": MAX_MEMORY_BYTES,
                                 "minimum_free_disk_bytes": MIN_FREE_DISK_BYTES,
                                 "parallel_jobs": 8},
                      "wrapper_imports_torch": False, "wrapper_queries_gpu": False},
                     ensure_ascii=False, indent=2))
    if not args.run:
        return 0
    result = execute(command, child_env, build, proof_dir, TIMEOUTS[args.phase],
                     {"phase": args.phase, "artifacts": artifacts, "source": source,
                      "source_identity": identity, "environment_snapshot": environment_snapshot,
                      "tool_paths": {k: str(v) for k, v in compilers.items()},
                      "tool_versions": tool_versions,
                      "cuda_layout": layout,
                      "child_env": child_env,
                      "prior_receipt": context.get("prior_receipt"),
                      "prior_build_extension": None if args.phase != "install" else
                          json.loads((proof_dir / "build.json").read_text())["built_extension"]})
    print(json.dumps({"phase": args.phase, "status": result["status"],
                      "return_code": result["return_code"],
                      "receipt": str(artifacts[0])}, ensure_ascii=False))
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
