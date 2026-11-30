#!/usr/bin/env python3
"""Export CPU-readable evidence after a successful official CMake build.

This utility does not import Torch, load extensions, query GPUs, install
packages, or run build commands. It copies/hashes phase artifacts, inspects
build metadata, and invokes read-only ELF/linkage/disassembly tools.
The output is an evidence bundle plus manifest ingredients, never a qualified
build manifest or a dispatch review.
"""

import argparse
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


REVISION = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
TARGET = "_C_stable_libtorch"
PHASES = ("configure", "build", "install")
TOOL_TIMEOUT = 180


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_record(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return {"path": str(path), "size_bytes": size, "sha256": h.hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def run_to_files(command, stdout_path, stderr_path, *, cwd=None, env=None, timeout=TOOL_TIMEOUT):
    with Path(stdout_path).open("xb") as out, Path(stderr_path).open("xb") as err:
        try:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=out, stderr=err,
                                    timeout=timeout, check=False)
            return {"command": list(map(str, command)), "return_code": result.returncode,
                    "timed_out": False}
        except subprocess.TimeoutExpired:
            return {"command": list(map(str, command)), "return_code": None,
                    "timed_out": True, "timeout_seconds": timeout}


def copy_verified(src, dst, expected=None):
    identity = file_record(src)
    if expected and (identity["size_bytes"] != expected.get("bytes")
                     or identity["sha256"] != expected.get("sha256")):
        raise ValueError(f"Receipt hash/size mismatch for {src}")
    shutil.copyfile(src, dst)
    return file_record(dst)


def load_phase_chain(proof, source, build):
    receipts = {}
    for phase in PHASES:
        path = proof / f"{phase}.json"
        data = json.loads(path.read_text())
        if (data.get("schema") != "current-vllm-direct-build-phase-v1"
                or data.get("phase") != phase or data.get("status") != "success"
                or data.get("return_code") != 0 or data.get("timed_out")
                or data.get("resource_aborted") is not None
                or data.get("interrupted_signal") is not None
                or data.get("wrapper_error") is not None):
            raise ValueError(f"{phase} phase is not a successful completed receipt")
        if Path(data.get("source_path", "")).resolve() != source.resolve():
            raise ValueError(f"{phase} receipt source path differs")
        if Path(data.get("build_path", "")).resolve() != build.resolve():
            raise ValueError(f"{phase} receipt build path differs")
        if data.get("source", {}).get("revision") != REVISION or not data["source"].get("clean"):
            raise ValueError(f"{phase} receipt is not the clean pinned source")
        for name in ("stdout", "stderr"):
            ref = data.get(name)
            if not isinstance(ref, dict) or ref.get("path") != str(proof / f"{phase}.{name}.log"):
                raise ValueError(f"{phase} receipt {name} reference is malformed")
            log_identity = file_record(ref["path"])
            if (log_identity["sha256"] != ref.get("sha256")
                    or log_identity["size_bytes"] != ref.get("bytes")):
                raise ValueError(f"{phase} {name} log differs from receipt")
        if phase != "configure":
            prior = receipts[PHASES[PHASES.index(phase) - 1]]
            prior_ref = data.get("prior_receipt") or {}
            if (prior_ref.get("phase") != prior["phase"]
                    or prior_ref.get("path") != str(proof / f"{prior['phase']}.json")
                    or prior_ref.get("sha256") != prior["receipt_sha256"]
                    or prior_ref.get("bytes") != file_record(proof / f"{prior['phase']}.json")["size_bytes"]):
                raise ValueError(f"{phase} receipt is not bound to the preceding phase")
            for key in ("source", "tool_paths", "tool_versions", "effective_build_environment", "cuda_layout"):
                if data.get(key) != prior["receipt"].get(key):
                    raise ValueError(f"{phase} receipt {key} differs from prior phase")
        receipts[phase] = {"phase": phase, "receipt_sha256": file_record(path)["sha256"],
                           "receipt": data}
    validate_configure_invocation(
        receipts["configure"]["receipt"].get("command", []),
        receipts["configure"]["receipt"].get("tool_paths", {}).get("cmake"), source, build)
    expected_commands = {
        "build": [receipts["build"]["receipt"].get("tool_paths", {}).get("cmake"),
                  "--build", str(build), "--target", TARGET, "--parallel", "8"],
        "install": [receipts["install"]["receipt"].get("tool_paths", {}).get("cmake"),
                    "--install", str(build), "--component", TARGET],
    }
    for phase, expected in expected_commands.items():
        if receipts[phase]["receipt"].get("command") != expected:
            raise ValueError(f"{phase} command differs from the reviewed direct-CMake phase")
    return receipts


def validate_configure_invocation(command, recorded_cmake, source, build):
    if (not command or command[0] != recorded_cmake
            or "-S" not in command or "-B" not in command
            or command.index("-S") + 1 >= len(command)
            or command.index("-B") + 1 >= len(command)
            or command[command.index("-S") + 1] != str(source)
            or command[command.index("-B") + 1] != str(build)):
        raise ValueError("Configure command/tool path does not match the selected source/build and recorded CMake")


def locate_extension(build, primary):
    build_files = [p for p in build.rglob(TARGET + "*.so") if p.is_file() and not p.is_symlink()]
    if len(build_files) != 1:
        raise ValueError(f"Expected exactly one build-tree {TARGET} ELF, found {len(build_files)}")
    built = file_record(build_files[0])
    if Path(build_files[0]).read_bytes()[:4] != b"\x7fELF":
        raise ValueError("Build-tree target is not ELF")
    installed_root = primary / "lib/python3.12/site-packages/vllm"
    installed_files = [p for p in installed_root.glob(TARGET + "*.so") if p.is_file() and not p.is_symlink()]
    if len(installed_files) != 1:
        raise ValueError(f"Expected exactly one installed {TARGET} ELF, found {len(installed_files)}")
    installed = file_record(installed_files[0])
    if Path(installed_files[0]).read_bytes()[:4] != b"\x7fELF":
        raise ValueError("Installed target is not an ELF")
    return build_files[0], installed_files[0], {"build_tree": built, "installed": installed}


def select_artifact_identity(identities, choice):
    key = {"build": "build_tree", "installed": "installed"}.get(choice)
    if key is None or key not in identities:
        raise ValueError(f"Unknown or missing extension artifact choice: {choice}")
    return identities[key]


def git_capture(path, args):
    result = subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                            timeout=30, check=False, text=True)
    if result.returncode:
        raise ValueError(f"git {' '.join(args)} failed in {path}: {result.stderr[:1000]}")
    return result.stdout.strip()


def verify_source_snapshot(source):
    revision = git_capture(source, ["rev-parse", "HEAD"])
    status = git_capture(source, ["status", "--porcelain", "--untracked-files=all"])
    if revision != REVISION or status:
        raise ValueError("Source checkout changed after the successful build phases")
    files = {}
    for name in ("pyproject.toml", "requirements/build/cuda.txt",
                 "tools/use_existing_torch.py", "csrc/layernorm_kernels.cu",
                 "csrc/torch_bindings.cpp"):
        working = (source / name).read_bytes()
        original = subprocess.run(["git", "-C", str(source), "show", f"{REVISION}:{name}"],
                                  capture_output=True, timeout=30, check=False)
        if original.returncode or original.stdout != working:
            raise ValueError(f"Current source bytes differ from the pinned Git object: {name}")
        files[name] = {"sha256": digest_bytes(working), "git_blob_sha1": hashlib.sha1(
            b"blob " + str(len(working)).encode() + b"\0" + working).hexdigest()}
    return {"revision": revision, "status_porcelain": status, "clean": True, "files": files}


def capture_dependencies(build, out):
    deps = []
    roots = sorted((build / "_deps").glob("*-src"))
    for path in roots:
        try:
            revision = git_capture(path, ["rev-parse", "HEAD"])
        except (ValueError, OSError, subprocess.TimeoutExpired):
            continue
        status = git_capture(path, ["status", "--porcelain", "--untracked-files=all"])
        submodules = git_capture(path, ["submodule", "status", "--recursive"])
        deps.append({"name": path.name, "path": str(path), "revision": revision,
                     "status_porcelain": status, "submodules": submodules})
    if len(deps) != 8:
        raise ValueError(f"Expected the eight Git FetchContent source trees, found {len(deps)}")
    write_json(out / "dependency-revisions.json", deps)
    return deps


def cub_header(cuda, source, build, out):
    candidates = [cuda / "targets/x86_64-linux/include/cub/version.cuh",
                  cuda / "include/cub/version.cuh", build / "_deps/cub-src/cub/version.cuh",
                  source / "third_party/cutlass/include/cub/version.cuh"]
    found = []
    for path in candidates:
        if path.is_file() and not path.is_symlink():
            raw = path.read_bytes()
            text = raw.decode("utf-8", errors="replace")
            macro = re.search(r"^\s*#\s*define\s+CUB_VERSION\s+(\d+)", text, re.M)
            found.append({"path": str(path), "sha256": digest_bytes(raw),
                          "cub_version_macro": None if macro is None else macro.group(1)})
    write_json(out / "cub-header-evidence.json", found)
    if not found or any(item["cub_version_macro"] is None for item in found):
        raise ValueError("Could not resolve a CUB version macro from the configured CUDA/source headers")
    return found


def capture_input_snapshots(source, lab_root, out):
    captured = {}
    source_names = ("pyproject.toml", "requirements/build/cuda.txt",
                    "tools/use_existing_torch.py", "csrc/layernorm_kernels.cu",
                    "csrc/torch_bindings.cpp")
    for name in source_names:
        src = source / name
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"Required pinned source/build input is missing: {name}")
        dst = out / "source-snapshot" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        captured[f"source-snapshot/{name}"] = copy_verified(src, dst)
    external = (
        "build/source-preflight/helper.diff",
        "build-proof/device-metadata.json",
    )
    for name in external:
        src = lab_root / name
        if src.is_file() and not src.is_symlink():
            dst = out / "input-snapshots" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            captured[f"input-snapshots/{name}"] = copy_verified(src, dst)
    return captured


def compile_flag_evidence(build, out, env, ninja):
    commands_path = build / "compile_commands.json"
    if not commands_path.is_file():
        raise ValueError("CMake compile_commands.json is missing")
    shutil.copyfile(commands_path, out / "compile_commands.json")
    rows = json.loads(commands_path.read_text())
    rmsnorm = []
    for row in rows:
        source = str(row.get("file", ""))
        argv = row.get("arguments")
        if argv is None:
            argv = row.get("command", "")
        if source.replace("\\", "/").lstrip("./").endswith("csrc/layernorm_kernels.cu"):
            rmsnorm.append({"directory": row.get("directory"), "file": source,
                            "arguments_or_command": argv})
    write_json(out / "rmsnorm-nvcc-compile-command.json", rmsnorm)
    if not rmsnorm:
        raise ValueError("No layernorm_kernels.cu command found in compile database")
    command_file = out / "stable-target-commands.stdout.log"
    stderr_file = out / "stable-target-commands.stderr.log"
    invocation = run_to_files([str(ninja), "-C", str(build), "-t", "commands", TARGET],
                              command_file, stderr_file, cwd=build, env=env, timeout=120)
    write_json(out / "stable-target-commands.status.json", invocation)
    if invocation["return_code"] != 0 or invocation["timed_out"]:
        raise ValueError("Read-only Ninja target-command extraction failed")
    return rmsnorm


def resolve_cub_header(candidates, rmsnorm_commands, build):
    candidate_paths = {item["path"]: item for item in candidates}
    tested = []
    for row in rmsnorm_commands:
        argv = row["arguments_or_command"]
        args = argv if isinstance(argv, list) else shlex.split(argv)
        include_dirs = []
        index = 0
        while index < len(args):
            arg = str(args[index])
            if arg in ("-I", "-isystem", "--include-path") and index + 1 < len(args):
                index += 1
                include_dirs.append(Path(args[index]))
            elif arg.startswith("-I") and len(arg) > 2:
                include_dirs.append(Path(arg[2:]))
            elif arg.startswith("-isystem") and len(arg) > len("-isystem"):
                include_dirs.append(Path(arg[len("-isystem"):]))
            index += 1
        base = Path(row.get("directory") or ".")
        if not base.is_absolute():
            base = build / base
        base = base.resolve(strict=False)
        for directory in include_dirs:
            if not directory.is_absolute():
                directory = base / directory
            directory = directory.resolve(strict=False)
            header = (directory / "cub/version.cuh").resolve(strict=False)
            if str(header) in candidate_paths:
                tested.append({"compile_source": row["file"], "include_dir": str(directory),
                               "header": candidate_paths[str(header)]})
                break
    unique = {item["header"]["path"]: item for item in tested}
    return {"status": "resolved_from_rmsnorm_nvcc_include_order" if len(unique) == 1 else "unresolved",
            "resolved": list(unique.values()),
            "reason": None if len(unique) == 1 else
                "Compile database did not identify one unique CUB version.cuh through the RMSNorm NVCC include order"}


def matching_ptx_entries(ptx_text, symbols):
    """Return exact `.entry` declarations for derived ELF symbols only."""
    wanted = set(symbols)
    matches = []
    for line in ptx_text.splitlines():
        match = re.match(r"^\s*(?:(?:\.visible)\s+)?\.entry\s+([^\s(]+)", line)
        if match and match.group(1).strip('"') in wanted:
            matches.append(line.strip())
    return matches


def extract_target_ptx_blocks(raw_ptx_path, symbols, output_path):
    """Stream one full PTX dump and retain only exact matching kernel blocks."""
    wanted = set(symbols)
    matches = []
    header_lines = []
    capturing = False
    body_started = False
    brace_depth = 0
    with Path(raw_ptx_path).open("r", errors="replace") as source, Path(output_path).open("x") as output:
        output.write("# Extracted from one unfiltered cuobjdump PTX dump; full raw dump is separately hashed.\n")
        for line in source:
            entry = re.match(r"^\s*(?:(?:\.visible)\s+)?\.entry\s+([^\s(]+)", line)
            if re.match(r"^\s*\.(?:version|target|address_size)\b", line):
                header_lines.append(line.strip())
            if not capturing and entry and entry.group(1).strip('"') in wanted:
                name = entry.group(1).strip('"')
                matches.append(line.strip())
                output.write(f"\n// Exact ELF symbol match: {name}\n")
                capturing = True
                body_started = False
                brace_depth = 0
            if capturing:
                output.write(line)
                opens, closes = line.count("{"), line.count("}")
                if opens:
                    body_started = True
                brace_depth += opens - closes
                if body_started and brace_depth <= 0:
                    capturing = False
    parsed = [m.group(1).strip('"') for line in matches
              if (m := re.match(r"^\s*(?:(?:\.visible)\s+)?\.entry\s+([^\s(]+)", line))]
    return {"ptx_header_lines": header_lines, "ptx_entry_lines": matches, "matched_symbols": parsed,
            "ptx_available": bool(matches), "target_block_file": str(output_path),
            "target_block_sha256": digest_bytes(Path(output_path).read_bytes()),
            "target_block_bytes": Path(output_path).stat().st_size}


def tool_artifacts(artifact, out, cuda, primary, env):
    tools = {}
    cuobjdump = shutil.which("cuobjdump", path=env.get("PATH"))
    ldd = shutil.which("ldd", path=env.get("PATH"))
    for name, path in (("cuobjdump", cuobjdump), ("ldd", ldd)):
        if path is None:
            tools[name] = {"available": False, "reason": "executable not found on recorded PATH"}
            continue
        tools[name] = {"available": True, "path": str(Path(path).resolve())}
    outputs = {}
    if ldd:
        libdirs = [str(p) for p in (primary / "lib", cuda / "targets/x86_64-linux/lib") if p.is_dir()]
        libdirs.extend(str(p) for p in (primary / "lib/python3.12/site-packages/nvidia").glob("*/lib") if p.is_dir())
        clean_env = dict(env)
        inherited = [part for part in clean_env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                     if part and "/stubs" not in part.casefold()]
        clean_env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys([*libdirs, *inherited]))
        if any("/stubs" in part for part in clean_env["LD_LIBRARY_PATH"].split(os.pathsep)):
            raise ValueError("Refusing to invoke ldd with CUDA stub libraries in LD_LIBRARY_PATH")
        outputs["ldd"] = run_to_files([ldd, str(artifact)], out / "ldd.stdout.log",
                                      out / "ldd.stderr.log", env=clean_env)
    if cuobjdump:
        symbol_status = run_to_files([cuobjdump, "--dump-elf-symbols", str(artifact)],
                                     out / "cuobjdump-elf-symbols.stdout.log",
                                     out / "cuobjdump-elf-symbols.stderr.log")
        if symbol_status["return_code"] == 0 and not symbol_status["timed_out"]:
            symbol_text = (out / "cuobjdump-elf-symbols.stdout.log").read_text(errors="replace")
            # Keep the exact emitted symbol spellings for the subsequent filter.
            symbols = sorted({token for line in symbol_text.splitlines()
                              for token in re.findall(r"(?:^|\s)(\S*fused_add_rms_norm_kernel\S*)(?=\s|$)", line)})
        else:
            symbols = []
        (out / "rmsnorm-kernel-symbols.txt").write_text("\n".join(symbols) + ("\n" if symbols else ""))
        symbol_status["derived_kernel_symbols"] = symbols
        outputs["elf_symbols"] = symbol_status
        elf_status = run_to_files([cuobjdump, "--dump-elf", str(artifact)],
                                  out / "cuobjdump-elf.stdout.log", out / "cuobjdump-elf.stderr.log")
        outputs["elf"] = elf_status
        if symbols:
            # Per-function PTX filtering can repeat the full fatbin PTX once per
            # symbol. Capture one full stream, then retain exact target blocks.
            raw_ptx = out / "cuobjdump-ptx-full.stdout.log"
            ptx_stderr = out / "cuobjdump-ptx-full.stderr.log"
            ptx_status = run_to_files([cuobjdump, "--dump-ptx", str(artifact)],
                                      raw_ptx, ptx_stderr)
            ptx_status["raw_dump"] = file_record(raw_ptx)
            ptx_status["filter_scope"] = "single unfiltered module dump; function filter intentionally omitted"
            ptx_blocks = extract_target_ptx_blocks(
                raw_ptx, symbols, out / "rmsnorm-ptx-target-blocks.txt")
            ptx_status.update(ptx_blocks)
            if ptx_status["return_code"] != 0 or ptx_status["timed_out"]:
                ptx_status["ptx_available"] = False
                ptx_status["unavailable_reason"] = "single full-module PTX extraction failed; see raw stderr"
            elif not ptx_blocks["ptx_available"]:
                ptx_status["unavailable_reason"] = "single full-module PTX contains no exact .entry for a derived kernel symbol"
            outputs["rmsnorm-ptx"] = ptx_status
            for label, flag in (("rmsnorm-resource", "--dump-resource-usage"),
                                ("rmsnorm-sass", "--dump-sass")):
                chunks = []
                statuses = []
                for index, symbol in enumerate(symbols):
                    temp_out = out / f".{label}-{index}.stdout.tmp"
                    temp_err = out / f".{label}-{index}.stderr.tmp"
                    status = run_to_files([cuobjdump, flag, "--function", symbol, str(artifact)],
                                          temp_out, temp_err)
                    statuses.append(status)
                    chunks.append((symbol, temp_out.read_bytes(), temp_err.read_bytes()))
                final_out = out / f"cuobjdump-{label}.stdout.log"
                final_err = out / f"cuobjdump-{label}.stderr.log"
                with final_out.open("xb") as stream:
                    for symbol, data, _ in chunks:
                        stream.write(f"### exact symbol: {symbol}\n".encode())
                        stream.write(data)
                with final_err.open("xb") as stream:
                    for symbol, _, data in chunks:
                        if data:
                            stream.write(f"### exact symbol: {symbol}\n".encode())
                            stream.write(data)
                for index in range(len(chunks)):
                    (out / f".{label}-{index}.stdout.tmp").unlink()
                    (out / f".{label}-{index}.stderr.tmp").unlink()
                status = {"commands": statuses, "derived_symbols": symbols,
                          "return_code": 0 if statuses and all(s.get("return_code") == 0 for s in statuses) else 1,
                          "timed_out": any(s.get("timed_out") for s in statuses)}
                outputs[label] = status
        else:
            for label in ("rmsnorm-resource", "rmsnorm-ptx", "rmsnorm-sass"):
                outputs[label] = {"available": False, "unavailable_reason":
                                  "No exact fused_add_rms_norm_kernel symbol could be derived from cuobjdump ELF symbols"}
    else:
        for label in ("elf", "rmsnorm-resource", "rmsnorm-ptx", "rmsnorm-sass"):
            outputs[label] = {"available": False, "unavailable_reason": "cuobjdump executable not found"}
    if "ldd" in outputs:
        stdout_path = out / "ldd.stdout.log"
        if stdout_path.is_file():
            text = stdout_path.read_text(errors="replace")
            outputs["ldd"]["missing_libraries"] = re.findall(r"^\s*(\S+)\s+=>\s+not found\s*$", text, re.M)
    return {"tools": tools, "commands": outputs}


def capture_explicit_package_proofs(args, out):
    captured = {}
    for label, root, names in (
        ("torch", args.torch_proof_dir, ("pip-freeze.txt", "pip-inspect.json", "new-environment-import.json", "status.json")),
        ("toolchain", args.toolchain_proof_dir, ("installed-host-explicit.txt", "installed-cuda-explicit.txt", "status.json")),
    ):
        if root is None:
            captured[label] = {"bound": False, "reason": "proof directory not explicitly supplied"}
            continue
        root = root.resolve(strict=True)
        captured[label] = {"bound": True, "directory": str(root), "files": {}}
        for name in names:
            path = root / name
            if path.is_file() and not path.is_symlink():
                dst = out / "input-snapshots" / label / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                captured[label]["files"][name] = copy_verified(path, dst)
            else:
                captured[label]["files"][name] = {"available": False}
    if args.cuda_assembly is None:
        captured["cuda_assembly"] = {"bound": False, "reason": "assembly JSON not explicitly supplied"}
    else:
        path = args.cuda_assembly.resolve(strict=True)
        dst = out / "input-snapshots/cuda-assembly.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        captured["cuda_assembly"] = {"bound": True, "file": copy_verified(path, dst)}
    return captured


def capture_rpath_evidence(build_so, installed_so, out, env):
    readelf = shutil.which("readelf", path=env.get("PATH"))
    if readelf is None:
        return {"available": False, "reason": "readelf executable not found on recorded PATH",
                "interpretation": "Build/install RPATH equivalence remains unreviewed."}
    records, lines = {}, {}
    for label, artifact in (("build", build_so), ("installed", installed_so)):
        stdout = out / f"readelf-{label}.stdout.log"
        stderr = out / f"readelf-{label}.stderr.log"
        records[label] = run_to_files([readelf, "--dynamic", "--wide", str(artifact)],
                                      stdout, stderr, env=env)
        if records[label].get("return_code") == 0 and not records[label].get("timed_out"):
            lines[label] = [line for line in stdout.read_text(errors="replace").splitlines()
                            if "RPATH" in line or "RUNPATH" in line]
        else:
            lines[label] = []
    diff = list(difflib.unified_diff(lines["build"], lines["installed"],
                                     fromfile="build RPATH/RUNPATH", tofile="installed RPATH/RUNPATH",
                                     lineterm=""))
    (out / "rpath-review.diff").write_text("\n".join(diff) + ("\n" if diff else ""))
    return {"available": True, "path": str(Path(readelf).resolve()), "commands": records,
            "build_rpath_lines": lines["build"], "installed_rpath_lines": lines["installed"],
            "difference": diff,
            "interpretation": "Differences are retained for human review; they are not classified as tampering."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build-dir", "proof-dir", "source", "primary-prefix", "cuda-prefix", "lab-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        help="New output directory; default is lab-root/build-proof/export-UTC-pid")
    parser.add_argument("--load-artifact", choices=("build", "installed"), default="build",
                        help="Artifact whose bytes are copied and inspected; RPATH differences remain review evidence")
    parser.add_argument("--torch-proof-dir", type=Path,
                        help="Explicit directory containing the accepted Torch environment receipts")
    parser.add_argument("--toolchain-proof-dir", type=Path,
                        help="Explicit directory containing the accepted toolkit package receipts")
    parser.add_argument("--cuda-assembly", type=Path,
                        help="Explicit full-toolkit assembly JSON to bind into the evidence bundle")
    args = parser.parse_args()
    build, proof, source = (p.resolve(strict=True) for p in (args.build_dir, args.proof_dir, args.source))
    primary, cuda = args.primary_prefix.resolve(strict=True), args.cuda_prefix.resolve(strict=True)
    lab_root = args.lab_root.resolve(strict=True)
    receipts = load_phase_chain(proof, source, build)
    source_identity = verify_source_snapshot(source)
    if not (build / "CMakeCache.txt").is_file() or not (build / "compile_commands.json").is_file():
        raise ValueError("Successful build evidence requires CMakeCache and compile_commands")
    build_extension = receipts["build"]["receipt"].get("built_extension")
    if not isinstance(build_extension, dict):
        raise ValueError("Successful build receipt has no built_extension identity")
    build_so, installed_so, extension_ids = locate_extension(build, primary)
    if extension_ids["build_tree"] != build_extension:
        raise ValueError("Build-tree ELF differs from the successful build receipt identity")
    install_receipt = receipts["install"]["receipt"]
    if (install_receipt.get("built_extension_unchanged_after_install") is not True
            or install_receipt.get("built_extension_after_install") != build_extension):
        raise ValueError("Install receipt does not confirm unchanged build-tree ELF bytes")
    default_out = lab_root / "build-proof" / f"export-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    out = (args.output or default_out).resolve(strict=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    try:
        artifact_records = {}
        for phase in PHASES:
            for suffix in ("json", "stdout.log", "stderr.log"):
                name = f"{phase}.{suffix}"
                source_file = proof / name
                artifact_records[name] = copy_verified(source_file, out / name)
        for name in ("CMakeCache.txt", "compile_commands.json"):
            artifact_records[name] = copy_verified(build / name, out / name)
        for label, path in (("build", build_so), ("installed", installed_so)):
            dest = out / f"{label}-{path.name}"
            shutil.copyfile(path, dest)
            artifact_records[dest.name] = file_record(dest)
        selected_so = build_so if args.load_artifact == "build" else installed_so
        selected_identity = select_artifact_identity(extension_ids, args.load_artifact)
        selected_copy = out / f"{args.load_artifact}-{selected_so.name}"
        if file_record(selected_copy)["sha256"] != selected_identity["sha256"]:
            raise ValueError("Selected copied extension bytes differ from the chosen artifact identity")
        canonical_copy = out / selected_so.name
        os.link(selected_copy, canonical_copy)
        artifact_records[canonical_copy.name] = file_record(canonical_copy)
        if not canonical_copy.name.startswith(TARGET):
            raise ValueError("Canonical runtime ELF name differs from the qualification contract")
        env = dict(receipts["install"]["receipt"].get("effective_build_environment", {}))
        rmsnorm_commands = compile_flag_evidence(
            build, out, env, Path(receipts["install"]["receipt"]["tool_paths"]["ninja"]))
        dep_records = capture_dependencies(build, out)
        cub_candidates = cub_header(cuda, source, build, out)
        cub_resolution = resolve_cub_header(cub_candidates, rmsnorm_commands, build)
        write_json(out / "cub-header-resolution.json", cub_resolution)
        input_snapshots = capture_input_snapshots(source, lab_root, out)
        package_proofs = capture_explicit_package_proofs(args, out)
        tool_records = tool_artifacts(canonical_copy, out, cuda, primary, env)
        tool_records["rpath_review"] = capture_rpath_evidence(build_so, installed_so, out, env)
        device_meta = lab_root / "build-proof/device-metadata.json"
        device = None
        if device_meta.is_file():
            device = file_record(device_meta)
            copy_verified(device_meta, out / "device-metadata.json")
            artifact_records["device-metadata.json"] = file_record(out / "device-metadata.json")
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name not in artifact_records:
                artifact_records[path.name] = file_record(path)
        ingredients = {
            "schema": "current-vllm-build-manifest-ingredients-v1",
            "qualification_status": "engineering_artifact_export_only_not_qualified",
            "upstream": {"revision": REVISION, "target": TARGET},
            "source": receipts["configure"]["receipt"]["source"],
            "source_snapshot_verified_at_export": source_identity,
            "phase_receipt_chain": {phase: {"sha256": receipts[phase]["receipt_sha256"],
                                               "prior": receipts[phase]["receipt"].get("prior_receipt")}
                                    for phase in PHASES},
            "software_toolchain": {k: receipts["configure"]["receipt"].get(k)
                                   for k in ("tool_paths", "tool_versions", "cuda_layout")},
            "extension": {"load_artifact_choice": args.load_artifact,
                          "selected_for_inspection": selected_identity,
                          "canonical_for_loading": file_record(canonical_copy),
                          "build_tree": extension_ids["build_tree"],
                          "installed": extension_ids["installed"],
                          "byte_difference": extension_ids["build_tree"]["sha256"] != extension_ids["installed"]["sha256"],
                          "interpretation": "Any build/install byte or RPATH difference is recorded for review; this exporter does not classify it as tampering."},
            "cub_header_evidence": {"candidates": cub_candidates, "resolution": cub_resolution},
            "fetchcontent_git_revisions": dep_records,
            "input_snapshots": input_snapshots,
            "explicit_package_proofs": package_proofs,
            "tool_outputs": tool_records,
            "device_metadata_input": device,
            "dispatch_review": {"status": "review_required_not_signed",
                                "note": "This exporter does not infer width, block size, reduction strategy, or qualification from build metadata."},
            "artifacts": artifact_records,
        }
        write_json(out / "manifest-ingredients.json", ingredients)
        write_json(out / "export-status.json", {"status": "evidence_exported_not_qualified",
                                                  "output": str(out), "gpu_queried": False,
                                                  "torch_imported": False, "extension_loaded": False,
                                                  "qualification_registered": False})
        sums = []
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name != "SHA256SUMS":
                sums.append(f"{file_record(path)['sha256']}  {path.name}")
        (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    except BaseException:
        # Preserve a partial new directory for diagnosis; never remove user data.
        raise
    print(json.dumps({"status": "evidence_exported_not_qualified", "output": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
