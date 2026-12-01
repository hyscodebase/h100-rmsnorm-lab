"""Local, finite, resumable coordinator. No GPU work occurs in this module.

Only the remote public ``cli.py qualify`` may enter runtime. The registered
plan, a reviewed configuration and byte-bound source/build pin are prerequisites.
This coordinator belongs to the contract's exact source-pinned controller set.
"""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import uuid

import contract as k

HOST = "traithon-h100"
DATA = PurePosixPath("/root/Data/h100-vllm034-cu126")
LAB = str(DATA / "lab")
PRIMARY = str(DATA / "env")
UPSTREAM_LOCAL_DISK = "/tmp/h100-vllm034-cu126/src/vllm"
MAX_ARCHIVE = 64 * 1024 * 1024
MAX_MEMBER = 16 * 1024 * 1024

# A single unit, never a remote queue. argv is serialized as JSON and the one
# remote shell command is shlex.join-quoted. No source/config text is evaluated.
REMOTE_CODE = r'''
import base64, hashlib, json, os, pathlib, signal, subprocess, sys, tarfile, time
q=json.loads(base64.b64decode(sys.argv[1],validate=True)); P=pathlib.Path
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
lab=P(q['lab']); unit=P(q['unit_dir']); output=unit/'record.json'
def check():
    for name,digest in q['controller'].items():
        if sha(lab/name)!=digest: raise ValueError('Remote frozen controller changed: '+name)
    for name,digest in q['source_files'].items():
        if sha(lab/name)!=digest: raise ValueError('Remote candidate/fixture source changed: '+name)
    if sha(q['source_pin'])!=q['pin_sha256'] or sha(q['build_manifest'])!=q['manifest_sha256']:
        raise ValueError('Remote pin/manifest bytes differ from reviewed local copies')
check()
qualification=P('/root/Data/h100-vllm034-cu126/qualification')
if qualification.resolve()!=qualification or unit.resolve()!=unit:
    raise ValueError('Remote output contains a symlinked ancestor')
if not unit.is_relative_to(qualification) or unit==qualification:
    raise ValueError('Remote unit is outside dedicated qualification output')
unit.parent.mkdir(parents=True,exist_ok=True)
if unit.parent.resolve()!=unit.parent: raise ValueError('Remote output ancestor changed')
unit.mkdir()  # Existing remote state is intentionally not overwritten/retried.
# Preserve TMPDIR so the public CLI uses the same shared GPU-lock namespace.
# Do not inherit arbitrary Python/preload, GPU mask or external lock-FD state.
environment={name:os.environ[name] for name in ('HOME','USER','LOGNAME','LANG','LC_ALL','TMPDIR') if name in os.environ}
environment.update(q['environment'])
command=[q['python'],str(lab/'experiments/current-two-physical-qualification/cli.py'),'qualify',
         '--upstream-source',q['upstream_source'],'--extension',q['extension'],
         '--build-manifest',q['build_manifest'],'--source-pin',q['source_pin'],
         '--rows',str(q['rows']),'--seed',str(q['seed']),'--output',str(output)]
started=time.time(); timed_out=False
with (unit/'cli.stdout').open('wb') as out,(unit/'cli.stderr').open('wb') as err:
    child=subprocess.Popen(command,stdout=out,stderr=err,env=environment,
                           close_fds=True,start_new_session=True)
    try: code=child.wait(timeout=q['outer_timeout_seconds'])
    except subprocess.TimeoutExpired:
        timed_out=True
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        code=child.wait(timeout=10)
check()
transport=dict(schema_version=1,cli_returncode=code,timed_out=timed_out,
               rows=q['rows'],seed=q['seed'],started_unix=started,finished_unix=time.time(),
               remote_record_path=str(output),pin_sha256=q['pin_sha256'],
               manifest_sha256=q['manifest_sha256'],controller=q['controller'],
               public_supervisor_environment=environment,
               worker_environment_scope='Private worker inherits this environment plus shared-lock FD and supervisor PID set by public cli.py')
(unit/'transport.json').write_text(json.dumps(transport,sort_keys=True)+'\n')
names=['cli.stdout','cli.stderr','transport.json']
if output.exists(): names.append('record.json')
artifacts=unit/'record-artifacts'
if artifacts.exists():
    if artifacts.is_symlink() or not artifacts.is_dir(): raise ValueError('Unsafe remote artifact directory')
    names += ['record-artifacts/'+p.name for p in sorted(artifacts.iterdir())]
total=0
for name in names:
    p=unit/name
    if p.is_symlink() or not p.is_file(): raise ValueError('Only regular remote files may be transported')
    size=p.stat().st_size; total+=size
    if size>q['max_member'] or total>q['max_archive']: raise ValueError('Remote archive exceeds bounds')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
    for name in names: archive.add(unit/name,arcname=name,recursive=False)
'''


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".campaign-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, k.canonical(value) + b"\n")


def jobs(plan):
    return [(rows, seed) for rows in plan["rows"] for seed in plan["seeds"]]


def key(plan, rows, seed):
    return "r%d-w%d-s%d" % (rows, plan["width"], seed)


def exact_keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("Unexpected or missing " + label + " fields")


def clean_text(value, label):
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise ValueError("Invalid " + label)
    return value


def remote_path(value, label):
    value = clean_text(value, label)
    # The actual unmodified build checkout is root-owned local disk; the Data
    # clone is NFS-owned. This one exact source path is the only /tmp exception.
    if label == "upstream_source" and value == UPSTREAM_LOCAL_DISK:
        return value
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or str(path) != value or not path.is_relative_to(DATA):
        raise ValueError("Remote " + label + " must be a canonical path under " + str(DATA))
    return value


def expected_environment(remote):
    primary, cuda = remote["primary_prefix"], remote["cuda_prefix"]
    return dict(PATH=primary + "/bin:" + cuda + "/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                LD_LIBRARY_PATH=primary + "/lib", CUDA_HOME=cuda, CUDACXX=cuda + "/bin/nvcc",
                CC=primary + "/bin/x86_64-conda-linux-gnu-gcc", CXX=primary + "/bin/x86_64-conda-linux-gnu-g++",
                CUDAHOSTCXX=primary + "/bin/x86_64-conda-linux-gnu-g++", TORCH_CUDA_ARCH_LIST="9.0",
                VLLM_BATCH_INVARIANT="0", PYTHONDONTWRITEBYTECODE="1",
                GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory", GIT_CONFIG_VALUE_0=LAB)


def load_config(path, root=k.ROOT):
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    exact_keys(config, ("schema_version", "reviewed", "review_url", "host", "local", "remote", "runtime_environment"), "config")
    if (type(config["schema_version"]) is not int or config["schema_version"] != 1
            or config["reviewed"] is not True or config["host"] != HOST
            or not str(config["review_url"]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/")):
        raise ValueError("Explicit reviewed configuration for traithon-h100 is required")
    exact_keys(config["local"], ("source_pin", "build_manifest", "source_identity", "state_dir", "results_dir"), "local config")
    for name, value in config["local"].items():
        candidate = Path(clean_text(value, "local " + name))
        if not candidate.is_absolute() or not candidate.resolve().is_relative_to(root.resolve()):
            raise ValueError("Local configuration paths must be absolute and inside this checkout")
        config["local"][name] = str(candidate.resolve())
    local = config["local"]
    if (local["state_dir"] == local["results_dir"]
            or any(Path(local[field]).is_relative_to(Path(local[out])) for field in ("source_pin", "build_manifest", "source_identity")
                   for out in ("state_dir", "results_dir"))):
        raise ValueError("Input evidence must be separate from coordinator state/results")
    exact_keys(config["remote"], ("lab", "primary_prefix", "cuda_prefix", "upstream_source", "extension",
                                  "source_pin", "build_manifest", "output_dir"), "remote config")
    for name, value in config["remote"].items():
        remote_path(value, name)
    remote = config["remote"]
    if remote["lab"] != LAB or remote["primary_prefix"] != PRIMARY:
        raise ValueError("Only the dedicated reviewed lab and primary environment are allowed")
    if not PurePosixPath(remote["output_dir"]).is_relative_to(DATA / "qualification") or remote["output_dir"] == str(DATA / "qualification"):
        raise ValueError("Remote output must be a dedicated child of Data qualification")
    if not PurePosixPath(remote["extension"]).name.startswith("_C_stable_libtorch") or not remote["extension"].endswith(".so"):
        raise ValueError("An explicit stable LibTorch extension path is required")
    if any("REPLACE" in value for section in (local, remote) for value in section.values()):
        raise ValueError("Replace all example placeholders before use")
    if config["runtime_environment"] != expected_environment(remote):
        raise ValueError("Explicit reviewed runtime environment differs; LD_LIBRARY_PATH must contain primary/lib only")
    return config, raw


def prepare_binding(plan, config_path, root=k.ROOT):
    """CPU identity binding only; the remote public CLI still runs check_build.

    Deliberately does not mint contract.PreparedQualification on the Mac: Linux
    extension/build artifacts must pass the genuine remote CPU frozen gate.
    """
    k.require_registered(plan)  # Must precede config, Git, state and SSH access.
    config, config_bytes = load_config(config_path, root)
    local = config["local"]
    pin_bytes = Path(local["source_pin"]).read_bytes()
    manifest_bytes = Path(local["build_manifest"]).read_bytes()
    identity_bytes = Path(local["source_identity"]).read_bytes()
    pin, manifest, identity = map(json.loads, (pin_bytes, manifest_bytes, identity_bytes))
    identity = identity.get("source_identity", identity)
    local_sources = k.local_sources(plan, root)
    if any(identity.get(name) != value for name, value in local_sources.items()):
        raise ValueError("Reviewed source identity differs from current pinned candidate/fixtures")
    upstream = identity["upstream"]
    if (upstream["revision"] != k.UPSTREAM or upstream["target"] != "_C_stable_libtorch"
            or upstream["critical_sources"][plan["upstream"]["kernel_path"]]["git_blob"] != k.KERNEL_BLOB):
        raise ValueError("Reviewed upstream source identity differs")
    identity_sha = k.sha(k.canonical(identity))
    revision = k.hex_value(pin["qualification_revision"], 40, "qualification revision")
    if (pin["study_id"] != plan["study_id"] or pin["upstream_revision"] != k.UPSTREAM
            or pin["build_manifest_sha256"] != k.sha(manifest_bytes)
            or pin["source_identity_sha256"] != identity_sha
            or set(pin["controller"]) != set(k.CONTROL_NAMES)
            or manifest.get("schema_version") != 1 or manifest.get("build_kind") != "unmodified_vllm_extension"
            or manifest.get("upstream") != {"revision": k.UPSTREAM, "target": "_C_stable_libtorch"}
            or manifest.get("source_identity_sha256") != identity_sha
            or pin["extension_sha256"] != manifest["extension"]["sha256"]):
        raise ValueError("Pin/manifest/source identity binding differs")
    k.hex_value(pin["extension_sha256"], 64, "extension SHA")
    if manifest["extension"]["sha256"] != plan["registration"]["prior_ablation_extension_sha256"]:
        raise ValueError("Current C extension differs from the qualified positive predecessor ELF")
    software = manifest["software"]
    if software["torch"] != plan["environment"]["torch"] or software["torch_cuda"] != plan["environment"]["torch_cuda"]:
        raise ValueError("Manifest software lane differs")
    remote = config["remote"]
    extension = PurePosixPath(manifest["extension"]["path"])
    if not extension.is_absolute():
        extension = PurePosixPath(remote["build_manifest"]).parent / extension
    if str(extension) != remote["extension"] or ".." in extension.parts:
        raise ValueError("Configured extension differs from the reviewed manifest path")
    for name, digest in pin["controller"].items():
        literal = k.git(root, "cat-file", "blob", revision + ":" + name)
        if k.sha(literal) != digest or (root / name).read_bytes() != literal:
            raise ValueError("Local controller differs from frozen source " + name)
    registration = plan["registration"]
    native_name = "results/wait-replay-factorial/summary.json"
    native = k.git(root, "cat-file", "blob", registration["prior_native_publication_revision"] + ":" + native_name)
    if k.sha(native) != registration["prior_native_summary_sha256"] or (root / native_name).read_bytes() != native:
        raise ValueError("Native closure differs from reviewed publication")
    k.validate_native_closure(json.loads(native))
    prior_current = k.prior_current_closure(plan, root)
    prior_positive, prior_positive_matched = k.prior_positive_closure(plan, root)
    configured_host = k.git(root, "config", "--get", "rmsnorm.host").decode().strip()
    if configured_host != HOST:
        raise ValueError("Git rmsnorm.host must be the verified traithon-h100 alias")
    binding = dict(schema_version=1, study_id=plan["study_id"], config_sha256=k.sha(config_bytes),
                   plan_sha256=k.sha((root / "experiments/current-two-physical-qualification/plan.json").read_bytes()),
                   pin_sha256=k.sha(pin_bytes), manifest_sha256=k.sha(manifest_bytes),
                   source_identity_file_sha256=k.sha(identity_bytes), source_identity_sha256=identity_sha,
                   extension_sha256=pin["extension_sha256"], qualification_revision=revision,
                   prior_native_summary_sha256=k.sha(native), controller=pin["controller"],
                   prior_current_summary_sha256=k.sha(prior_current),
                   prior_positive_summary_sha256=k.sha(prior_positive),
                   prior_positive_matched_audit_sha256=k.sha(prior_positive_matched),
                   source_files={name: value["sha256"] for definition in local_sources.values()
                                 for name, value in definition["sources"].items()},
                   coordinator_sha256=k.sha(Path(__file__).read_bytes()))
    binding["binding_sha256"] = k.sha(k.canonical(binding))
    return config, binding, dict(manifest=manifest, identity=identity)


@contextmanager
def local_lock(state):
    state.mkdir(parents=True, exist_ok=True)
    with (state / "coordinator.lock").open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another local coordinator holds this campaign lock") from exc
        yield


def unpack(data):
    """Read bounded regular members only; never call tar.extract/extractall."""
    if len(data) > MAX_ARCHIVE:
        raise ValueError("Transport archive exceeds size limit")
    files, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or "\\" in name or str(path) != name or name in files
                    or len(files) >= 256 or member.size < 0 or member.size > MAX_MEMBER):
                raise ValueError("Unsafe or oversized transport member")
            if (name not in {"transport.json", "record.json", "cli.stdout", "cli.stderr"}
                    and re.fullmatch(r"record-artifacts/[a-f0-9]{64}-[a-f0-9]{64}\.(ptx|cubin|sass|ttgir)", name) is None):
                raise ValueError("Unregistered transport member name")
            total += member.size
            if total > MAX_ARCHIVE:
                raise ValueError("Expanded transport archive exceeds size limit")
            stream = archive.extractfile(member)
            content = stream.read(member.size + 1)
            if len(content) != member.size:
                raise ValueError("Truncated transport member")
            files[name] = content
    if not {"transport.json", "cli.stdout", "cli.stderr"}.issubset(files):
        raise ValueError("Transport archive lacks actual public CLI logs/receipt")
    return files


def stable_codegen(metadata):
    return dict(num_warps=metadata["num_warps"],
                artifact_sha256={name: metadata["artifact_sha256"][name] for name in ("ptx", "cubin")},
                **{name: metadata[name] for name in ("n_regs", "n_spills") if name in metadata})


def pointer_contract(pointers, rows, width):
    exact_keys(pointers, ("input", "residual", "weight"), "observed pointer")
    spans = []
    for name in ("input", "residual", "weight"):
        value = pointers[name]
        size = width * 2 if name == "weight" else rows * width * 2
        if type(value) is not int or value <= 0 or value % 16 or any(value < hi and lo < value + size for lo, hi in spans):
            raise ValueError("Invalid/disjointness-violating observed buffer pointers")
        spans.append((value, value + size))


def validate_record(plan, binding, evidence, config, rows, seed, files, code):
    """Accept complete positive or complete numerical-negative observations only."""
    if code not in (0, 2):
        raise ValueError("Runtime/provenance failure is not an accepted numerical unit")
    record = json.loads(files["record.json"])
    proof = dict(qualification_revision=binding["qualification_revision"], pin_sha256=binding["pin_sha256"],
                 prior_native_summary_sha256=binding["prior_native_summary_sha256"],
                 prior_current_summary_sha256=binding["prior_current_summary_sha256"],
                 prior_positive_summary_sha256=binding["prior_positive_summary_sha256"],
                 prior_positive_matched_audit_sha256=binding["prior_positive_matched_audit_sha256"])
    fixed = dict(study_id=plan["study_id"], rows=rows, width=plan["width"], seed=seed, dtype=plan["dtype"],
                 epsilon=plan["epsilon"], plan_sha256=binding["plan_sha256"], qualification_proof=proof,
                 source_identity_sha256=binding["source_identity_sha256"], source_identity=evidence["identity"],
                 build_manifest_sha256=binding["manifest_sha256"], build_manifest=evidence["manifest"],
                 extension_sha256=binding["extension_sha256"], performance_collection=False,
                 supervisor_closed=True, supervisor_returncode=code, runtime_stage="all_fixture_passes_completed")
    if any(k.canonical(record.get(name)) != k.canonical(value) for name, value in fixed.items()):
        raise ValueError("Unit record identity, closed supervisor or completion fields differ")
    count = len(plan["fixtures"]) * plan["passes_per_fixture"]
    if any(type(record.get(name)) is not int or record[name] != count for name in ("baseline_call_count", "candidate_call_count")):
        raise ValueError("Unit did not retain every registered numerical call")
    times = [datetime.fromisoformat(record[name]) for name in ("started_utc", "finished_utc", "supervisor_closed_utc")]
    if any(value.tzinfo is None for value in times) or times != sorted(times):
        raise ValueError("Unit timestamps are not timezone-aware and ordered")
    manifest = evidence["manifest"]
    if record.get("environment") != {**manifest["gpu"], **{name: manifest["software"][name] for name in ("torch", "torch_cuda", "python", "triton")}}:
        raise ValueError("Observed runtime environment differs from reviewed build")
    if not isinstance(record.get("loaded_schema"), str) or not record["loaded_schema"].startswith("_C::fused_add_rms_norm("):
        raise ValueError("No observed current-source operator schema")
    if not isinstance(record.get("dispatch_scope"), str) or not record["dispatch_scope"]:
        raise ValueError("No recorded runtime dispatch scope")
    cases = record["fixtures"]
    if [case["fixture"] for case in cases] != plan["fixtures"]:
        raise ValueError("Fixture grid is incomplete, duplicated or reordered")
    initial = record["candidate_codegen"]
    if initial["num_warps"] != 2:
        raise ValueError("Candidate launch geometry differs")
    observations = record["codegen_observations"]
    wanted_observations = [(name, index) for name in plan["fixtures"] for index in range(plan["passes_per_fixture"])]
    if [(item["fixture"], item["pass_index"]) for item in observations] != wanted_observations:
        raise ValueError("Compiled-code observation grid is incomplete")
    required_artifacts = {}
    for item in [initial, *observations]:
        if stable_codegen(item) != stable_codegen(initial):
            raise ValueError("Stable candidate PTX/cubin/launch identity changed")
        binary = k.hex_value(item["artifact_sha256"]["cubin"], 64, "cubin hash")
        for kind, digest in item["artifact_sha256"].items():
            if kind not in ("ptx", "cubin", "sass", "ttgir"):
                raise ValueError("Unexpected compiled artifact kind")
            k.hex_value(digest, 64, "compiled artifact hash")
            required_artifacts[binary + "-" + digest + "." + kind] = digest
    all_passed = True
    for case in cases:
        if len(case["input_sha256"]) != 3:
            raise ValueError("Missing fixture input hashes")
        for digest in case["input_sha256"]:
            k.hex_value(digest, 64, "input hash")
        passes = case["passes"]
        if len(passes) != plan["passes_per_fixture"]:
            raise ValueError("Missing fixture recheck")
        for index, item in enumerate(passes):
            if (item["pass_index"] != index or item["phase"] != ("first_pass_codegen_capture" if index == 0 else "post_binary_recheck")
                    or item["candidate_cubin_sha256"] != initial["artifact_sha256"]["cubin"]):
                raise ValueError("Fixture pass or binary recheck identity differs")
            pointer_contract(item["baseline_pointers"], rows, plan["width"])
            pointer_contract(item["candidate_pointers"], rows, plan["width"])
            exact_keys(item["bit_mismatches"], ("normalized_output", "updated_residual"), "mismatch")
            outputs = item["output_sha256"]
            exact_keys(outputs, ("baseline", "candidate"), "output hash")
            for values in outputs.values():
                if len(values) != 2:
                    raise ValueError("Missing output hash")
                for digest in values:
                    k.hex_value(digest, 64, "output hash")
            labels = ("normalized_output", "updated_residual")
            nonzero = set()
            for column, label in enumerate(labels):
                mismatches = item["bit_mismatches"][label]
                if type(mismatches) is not int or not 0 <= mismatches <= rows * plan["width"]:
                    raise ValueError("Invalid bit mismatch count")
                if bool(mismatches) == (outputs["baseline"][column] == outputs["candidate"][column]):
                    raise ValueError("Output hash and mismatch count disagree")
                if mismatches:
                    nonzero.add(label)
                    first = item["first_differences"][label]
                    if (any(type(first[name]) is not int for name in ("row", "column", "baseline_bits", "candidate_bits"))
                            or not 0 <= first["row"] < rows or not 0 <= first["column"] < plan["width"]
                            or not 0 <= first["baseline_bits"] <= 65535 or not 0 <= first["candidate_bits"] <= 65535
                            or first["baseline_bits"] == first["candidate_bits"]):
                        raise ValueError("Invalid first mismatch coordinate/bits")
            passed = not nonzero
            if set(item["first_differences"]) != nonzero or item["passed"] is not passed:
                raise ValueError("Mismatch observation/pass flag disagreement")
            all_passed = all_passed and passed
        if case["passed"] is not all(item["passed"] for item in passes):
            raise ValueError("Fixture acceptance flag disagrees")
    status = "qualified" if all_passed else "numerical_rejection"
    if record["status"] != status or record["gate_passed"] is not all_passed or code != (0 if all_passed else 2):
        raise ValueError("Numerical outcome/returncode disagrees")
    artifacts = record["compiled_artifacts"]
    if set(artifacts) != set(required_artifacts):
        raise ValueError("Compiled artifact inventory incomplete")
    unit = PurePosixPath(config["remote"]["output_dir"]) / key(plan, rows, seed)
    wanted_files = {"record.json", "transport.json", "cli.stdout", "cli.stderr"}
    for name, digest in required_artifacts.items():
        descriptor = artifacts[name]
        member = "record-artifacts/" + name
        if (descriptor != {"path": str(unit / member), "sha256": digest}
                or member not in files or k.sha(files[member]) != digest):
            raise ValueError("Actual compiled artifact missing or changed")
        wanted_files.add(member)
    if set(files) != wanted_files:
        raise ValueError("Unexpected transport archive member")
    return record


def request_for(plan, config, binding, rows, seed):
    remote = config["remote"]
    return dict(lab=remote["lab"], python=remote["primary_prefix"] + "/bin/python", upstream_source=remote["upstream_source"],
                extension=remote["extension"], source_pin=remote["source_pin"], build_manifest=remote["build_manifest"],
                unit_dir=str(PurePosixPath(remote["output_dir"]) / key(plan, rows, seed)), rows=rows, seed=seed,
                environment=config["runtime_environment"], pin_sha256=binding["pin_sha256"], manifest_sha256=binding["manifest_sha256"],
                controller=binding["controller"], source_files=binding["source_files"],
                outer_timeout_seconds=plan["maximum_unit_seconds"] + plan["cleanup_grace_seconds"] + 30,
                max_member=MAX_MEMBER, max_archive=MAX_ARCHIVE)


def ssh_unit(request, config, *, capture_dir):
    encoded = base64.b64encode(k.canonical(request)).decode("ascii")
    remote_command = shlex.join([request["python"], "-c", REMOTE_CODE, encoded])
    command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", config["host"], remote_command]
    # File-backed capture preserves partial opaque bytes even if this local
    # process is interrupted. Incomplete tar bytes are evidence, never accepted.
    stdout_path, stderr_path = capture_dir / "ssh.stdout.partial", capture_dir / "ssh.stderr.partial"
    code, timed_out = None, False
    with stdout_path.open("xb") as out, stderr_path.open("xb") as err:
        try:
            result = subprocess.run(command, stdout=out, stderr=err, timeout=request["outer_timeout_seconds"] + 60)
            code = result.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            for stream in (out, err):
                stream.flush()
                os.fsync(stream.fileno())
    return dict(returncode=code, stdout=stdout_path.read_bytes(), stderr=stderr_path.read_bytes(), timed_out=timed_out)


def accept_transport(plan, config, binding, evidence, rows, seed, files):
    transport = json.loads(files["transport.json"])
    remote_record = str(PurePosixPath(config["remote"]["output_dir"]) / key(plan, rows, seed) / "record.json")
    if (transport.get("schema_version") != 1 or transport.get("timed_out") is not False
            or transport.get("rows") != rows or transport.get("seed") != seed
            or transport.get("remote_record_path") != remote_record
            or transport.get("pin_sha256") != binding["pin_sha256"]
            or transport.get("manifest_sha256") != binding["manifest_sha256"]
            or transport.get("controller") != binding["controller"]):
        raise ValueError("Remote transport identity/timeout disagreement")
    environment = transport["public_supervisor_environment"]
    extra = set(environment) - set(config["runtime_environment"])
    if (any(environment.get(name) != value for name, value in config["runtime_environment"].items())
            or not extra.issubset({"HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR"})):
        raise ValueError("Actual public-supervisor environment differs from reviewed configuration")
    code = transport["cli_returncode"]
    if type(code) is not int or code not in (0, 2):
        raise ValueError("Public qualifier runtime/provenance failure; no automatic retry")
    record = validate_record(plan, binding, evidence, config, rows, seed, files, code)
    return code, record


def resume_records(plan, config, binding, evidence):
    state = Path(config["local"]["state_dir"])
    binding_path = state / "binding.json"
    attempts = state / "attempts"
    if binding_path.exists():
        if json.loads(binding_path.read_bytes()) != binding:
            raise ValueError("Resume refused: pin, manifest, source or coordinator/config bytes changed")
    elif attempts.exists() and any(attempts.iterdir()):
        raise ValueError("Ambiguous attempts without an original campaign binding")
    completed = {}
    if not attempts.exists():
        record_dir = Path(config["local"]["results_dir"]) / "records"
        if record_dir.exists() and any(record_dir.iterdir()):
            raise ValueError("Canonical records without original attempt history; refusing duplicate execution")
        return completed
    for directory in sorted(attempts.iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Unsafe local attempt state")
        receipt_path = directory / "receipt.json"
        if not receipt_path.is_file():
            raise ValueError("Resume refused: attempt without durable closing receipt")
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get("phase") != "accepted" or receipt.get("binding_sha256") != binding["binding_sha256"]:
            raise ValueError("Resume refused: failed, interrupted or ambiguous attempt must be reviewed; no retry")
        rows, seed = receipt["rows"], receipt["seed"]
        if (rows, seed) not in jobs(plan) or (rows, seed) in completed:
            raise ValueError("Unregistered or duplicate accepted unit")
        exact_keys(receipt["transport_sha256"], ("ssh.stdout.tar.gz", "ssh.stderr", "ssh.json", "request.json"), "original transport inventory")
        for name, digest in receipt["transport_sha256"].items():
            if k.sha((directory / name).read_bytes()) != digest:
                raise ValueError("Original SSH transport bytes or returncode changed")
        if (json.loads((directory / "ssh.json").read_bytes()) != {"returncode": 0, "timed_out": False}
                or json.loads((directory / "request.json").read_bytes()) != request_for(plan, config, binding, rows, seed)):
            raise ValueError("Original successful SSH status/request differs")
        files = unpack((directory / "ssh.stdout.tar.gz").read_bytes())
        code, record = accept_transport(plan, config, binding, evidence, rows, seed, files)
        if receipt["files_sha256"] != {name: k.sha(data) for name, data in files.items()} or receipt["cli_returncode"] != code:
            raise ValueError("Accepted receipt/file inventory changed")
        for name, data in files.items():
            path = directory / "downloaded" / name
            if not path.is_file() or path.is_symlink() or path.read_bytes() != data:
                raise ValueError("Accepted extracted evidence missing or changed")
        canonical = Path(config["local"]["results_dir"]) / "records" / (key(plan, rows, seed) + ".json")
        if not canonical.is_file() or canonical.read_bytes() != files["record.json"]:
            raise ValueError("Accepted canonical record missing or changed")
        completed[rows, seed] = record
    record_dir = Path(config["local"]["results_dir"]) / "records"
    expected = {key(plan, rows, seed) + ".json" for rows, seed in completed}
    if record_dir.exists() and {path.name for path in record_dir.iterdir()} != expected:
        raise ValueError("Unreferenced canonical record; review required before any new unit")
    return completed


def run_campaign(plan, config_path, *, prepare=prepare_binding, runner=ssh_unit):
    k.require_registered(plan)  # Explicit first guard, even when helpers are injected in CPU tests.
    config, binding, evidence = prepare(plan, config_path)
    state = Path(config["local"]["state_dir"])
    with local_lock(state):
        completed = resume_records(plan, config, binding, evidence)
        def rejected_result():
            return dict(state='numerical_rejection',completed_units=len(completed),
                numerical_rejections=sum(r['status']=='numerical_rejection' for r in completed.values()),
                observed_calls_per_implementation=sum(r['candidate_call_count'] for r in completed.values()),
                next_unit_started=False,performance_collection=False),2
        if any(r['status']=='numerical_rejection' for r in completed.values()):
            return rejected_result()
        if not (state / "binding.json").exists():
            write_json(state / "binding.json", binding)
        for rows, seed in jobs(plan):
            if (rows, seed) in completed:
                continue
            if (state / "PAUSED").exists():
                return dict(state="paused", completed_units=len(completed)), 0
            attempt = state / "attempts" / (key(plan, rows, seed) + "-" + str(uuid.uuid4()))
            attempt.mkdir(parents=True)
            receipt = dict(schema_version=1, phase="started", rows=rows, seed=seed, started_utc=now(),
                           binding_sha256=binding["binding_sha256"], attempt=attempt.name,
                           execution_status="Unconfirmed until a complete supervised unit is fetched and validated")
            write_json(attempt / "receipt.json", receipt)
            try:
                request = request_for(plan, config, binding, rows, seed)
                write_json(attempt / "request.json", request)
                result = runner(request, config, capture_dir=attempt)
                atomic(attempt / "ssh.stdout.tar.gz", result["stdout"])
                atomic(attempt / "ssh.stderr", result["stderr"])
                write_json(attempt / "ssh.json", {name: result[name] for name in ("returncode", "timed_out")})
                for name in ("ssh.stdout.partial", "ssh.stderr.partial"):
                    (attempt / name).unlink(missing_ok=True)
                if result["returncode"] != 0 or result["timed_out"]:
                    raise ValueError("SSH failed or transport timed out; remote progress is uncertain")
                files = unpack(result["stdout"])
                for name, data in files.items():
                    atomic(attempt / "downloaded" / name, data)
                code, record = accept_transport(plan, config, binding, evidence, rows, seed, files)
                destination = Path(config["local"]["results_dir"]) / "records" / (key(plan, rows, seed) + ".json")
                if destination.exists():
                    raise ValueError("Unexpected existing canonical record; preserving all evidence")
                atomic(destination, files["record.json"])
                receipt.update(phase="accepted", finished_utc=now(), cli_returncode=code,
                               outcome=record["status"], files_sha256={name: k.sha(data) for name, data in files.items()},
                               transport_sha256={name: k.sha((attempt / name).read_bytes()) for name in
                                                 ("ssh.stdout.tar.gz", "ssh.stderr", "ssh.json", "request.json")},
                               execution_status="Closed public supervisor; complete numerical fixture grid retained")
                write_json(attempt / "receipt.json", receipt)
                completed[rows, seed] = record
                if code==2:
                    return rejected_result()
            except Exception as exc:
                receipt.update(phase="aborted", finished_utc=now(), error=type(exc).__name__ + ": " + str(exc))
                write_json(attempt / "receipt.json", receipt)
                raise
        numerical = sum(record["status"] == "numerical_rejection" for record in completed.values())
        return dict(state="complete", completed_units=len(completed), numerical_rejections=numerical,
                    observed_calls_per_implementation=sum(record["candidate_call_count"] for record in completed.values()),
                    performance_collection=False), 2 if numerical else 0


def local_status(plan, config):
    state = Path(config["local"]["state_dir"])
    receipts = []
    for path in sorted((state / "attempts").glob("*/receipt.json")):
        value = json.loads(path.read_bytes())
        receipts.append({name: value.get(name) for name in ("attempt", "phase", "rows", "seed", "outcome", "error")})
    accepted = sum(item["phase"] == "accepted" for item in receipts)
    directories = list((state / "attempts").glob("*"))
    ambiguous = len(directories) != len(receipts) or any(item["phase"] != "accepted" for item in receipts)
    status = ("review_required" if ambiguous else "numerical_rejection" if any(r.get('outcome')=='numerical_rejection' for r in receipts)
              else "complete" if accepted == len(jobs(plan)) else "paused" if (state / "PAUSED").exists() else "idle")
    return dict(state=status, registered=plan["registered"], accepted_receipts=accepted, planned_units=len(jobs(plan)),
                receipts=receipts, scope="Local receipt status only; no remote query or scientific revalidation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "status", "pause", "resume", "run"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        plan = k.load_plan()
        if args.run:
            # Do not move this below config parsing or any external operation.
            k.require_registered(plan)
            if args.config is None:
                raise ValueError("--config is required")
            result, code = run_campaign(plan, args.config)
            print(json.dumps(result, indent=2))
            return code
        if args.dry_run:
            per_unit = len(plan["fixtures"]) * plan["passes_per_fixture"]
            if args.config is not None:
                load_config(args.config)  # Path/config structure only; no Git/SSH/build capability.
            print(json.dumps(dict(state="planning_cpu_only", registered=plan["registered"], no_ssh=True,
                                  units=[dict(rows=rows, width=plan["width"], seed=seed) for rows, seed in jobs(plan)],
                                  planned_calls_per_implementation=per_unit * len(jobs(plan)),
                                  planned_combined_calls=2 * per_unit * len(jobs(plan)), performance_collection=False), indent=2))
            return 0
        if args.config is None:
            raise ValueError("--config is required for local status/pause/resume")
        config, _ = load_config(args.config)
        state = Path(config["local"]["state_dir"])
        if args.pause:
            write_json(state / "PAUSED", dict(requested_utc=now(), scope="Pause after current atomic unit; no remote command"))
        elif args.resume:
            (state / "PAUSED").unlink(missing_ok=True)
        print(json.dumps(local_status(plan, config), indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(state="refused", reason=str(exc), type=type(exc).__name__)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
