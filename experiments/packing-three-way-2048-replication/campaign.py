"""Resumable local coordinator for the one-unit remote H100 supervisor."""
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

import design
import preparation
import protocol

HOST = "traithon-h100"
DATA = PurePosixPath("/root/Data/h100-vllm034-cu126")
MAX_ARCHIVE = 64 * 1024 * 1024
MAX_MEMBER = 16 * 1024 * 1024

REMOTE_CODE = r'''
import base64, hashlib, json, os, pathlib, signal, subprocess, sys, tarfile, time
P=pathlib.Path
q=json.loads(base64.b64decode(sys.argv[1],validate=True))
sha=lambda b:hashlib.sha256(b).hexdigest()
required={'schema_version','study_id','mode','pool','seed','config_sha256','binding_sha256','attempt_id',
          'lab','python','extension','qualification_root','unit_dir','output','timing_pin','outer_timeout_seconds',
          'max_archive','max_member','environment','source_files','input_files'}
if set(q)!=required or q['schema_version']!=1: raise ValueError('Remote request schema differs')
lab=P(q['lab']);unit=P(q['unit_dir']);output=unit/'record.json'
def checked_file(path,digest,label):
    p=P(path)
    if p.is_symlink() or p.resolve()!=p or not p.is_file() or sha(p.read_bytes())!=digest:
        raise ValueError('Remote '+label+' differs from its frozen SHA256')
def check_sources():
    for name,digest in q['source_files'].items():
        path=lab/name
        if not path.resolve().is_relative_to(lab): raise ValueError('Controller path escaped the source checkout')
        checked_file(path,digest,'controller '+name)
    for path,digest in q['input_files'].items():
        if not P(path).is_relative_to(P('/root/Data/h100-vllm034-cu126')):
            raise ValueError('Input path escaped the reviewed H100 data root')
        checked_file(path,digest,'input '+path)
check_sources()
qualification=P(q['qualification_root']);qualification.mkdir(parents=True,exist_ok=True)
if (lab.resolve()!=lab or qualification.resolve()!=qualification or unit.resolve()!=unit
        or not unit.is_relative_to(qualification) or output!=unit/'record.json'
        or q['output']!=str(output)):
    raise ValueError('Remote output is outside the canonical qualification tree')
unit.parent.mkdir(parents=True,exist_ok=True)
if unit.parent.resolve()!=unit.parent or unit.exists() or unit.is_symlink():
    raise ValueError('Remote unit path exists or an output ancestor changed')
unit.mkdir()
env=dict(q['environment'])
cli=lab/'experiments/packing-three-way-2048-replication/cli.py'
command=[q['python'],str(cli),'qualify','--mode',q['mode'],'--seed',str(q['seed']),
         '--output',str(output),'--extension',q['extension']]
if q['pool'] is not None: command += ['--pool',str(q['pool'])]
if q['timing_pin'] is not None: command += ['--timing-pin',q['timing_pin']]
started=time.time();timed_out=False
with (unit/'cli.stdout').open('wb') as out,(unit/'cli.stderr').open('wb') as err:
    child=subprocess.Popen(command,stdout=out,stderr=err,env=env,close_fds=True,start_new_session=True)
    try: code=child.wait(timeout=q['outer_timeout_seconds'])
    except subprocess.TimeoutExpired:
        timed_out=True
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        code=child.wait(timeout=10)
check_sources()
transport=dict(schema_version=1,cli_returncode=code,timed_out=timed_out,mode=q['mode'],pool=q['pool'],seed=q['seed'],
               started_unix=started,finished_unix=time.time(),remote_record_path=str(output),
               binding_sha256=q['binding_sha256'],source_files=q['source_files'],input_files=q['input_files'],
               public_supervisor_environment=env)
(unit/'transport.json').write_text(json.dumps(transport,sort_keys=True)+'\n')
names=['cli.stdout','cli.stderr','transport.json']
if output.exists(): names.append('record.json')
artifact_dir=unit/(output.stem+'-artifacts')
if artifact_dir.exists():
    if artifact_dir.is_symlink() or not artifact_dir.is_dir(): raise ValueError('Unsafe artifact directory')
    names += ['record-artifacts/'+p.name for p in sorted(artifact_dir.iterdir())]
total=0
for name in names:
    p=unit/name
    if p.is_symlink() or not p.is_file(): raise ValueError('Only regular evidence files may be transported')
    size=p.stat().st_size;total+=size
    if size>q['max_member'] or total>q['max_archive']: raise ValueError('Transport archive size limit exceeded')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
    for name in names: archive.add(unit/name,arcname=name,recursive=False)
'''


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".threeway-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, value):
    atomic(path, canonical(value) + b"\n")


def exact_keys(value, wanted, label):
    if not isinstance(value, dict) or set(value) != set(wanted):
        raise ValueError("Missing or unexpected " + label + " fields")


def safe_absolute(value, label):
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise ValueError("Invalid " + label)
    path = Path(value)
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError(label + " must be a canonical absolute path")
    return path


def load_config(path, root):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Campaign config must be inside the current checkout")
    config_bytes = path.read_bytes()
    config = json.loads(config_bytes)
    exact_keys(config, ("schema_version", "reviewed", "review_url", "host", "local", "remote", "environment"), "config")
    if (config["schema_version"] != 1 or config["reviewed"] is not True or config["host"] != HOST
            or not config["review_url"].startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/")):
        raise ValueError("An explicitly reviewed traithon-h100 config is required")
    exact_keys(config["local"], ("state_dir", "results_dir"), "local config")
    for name in ("state_dir", "results_dir"):
        resolved = safe_absolute(config["local"][name], "local " + name)
        if not resolved.is_relative_to(root):
            raise ValueError("Local campaign paths must stay inside this checkout")
        config["local"][name] = str(resolved)
    if config["local"]["state_dir"] == config["local"]["results_dir"]:
        raise ValueError("Coordinator state and experiment records need separate directories")
    remote = config["remote"]
    exact_keys(remote, ("lab", "python", "extension", "qualification_root", "primary_prefix", "cuda_prefix"), "remote config")
    for name, value in remote.items():
        path_value = PurePosixPath(value)
        if (not isinstance(value, str) or not path_value.is_absolute() or ".." in path_value.parts
                or str(path_value) != value or not path_value.is_relative_to(DATA)):
            raise ValueError("Remote " + name + " must be a canonical path under the H100 data root")
    if remote["python"] != str(PurePosixPath(remote["primary_prefix"]) / "bin/python"):
        raise ValueError("Remote Python must be the reviewed environment interpreter")
    if not isinstance(config["environment"], dict) or set(config["environment"]) != {
            "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR",
            "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDACXX", "CC", "CXX", "CUDAHOSTCXX",
            "TORCH_CUDA_ARCH_LIST", "VLLM_BATCH_INVARIANT", "PYTHONDONTWRITEBYTECODE",
            "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0"}:
        raise ValueError("Runtime environment must exactly match the reviewed H100 stack")
    return config, sha(config_bytes)


@contextmanager
def local_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another local three-way coordinator holds the campaign lock") from exc
        yield


def controls_from_pin(root, plan):
    registration = plan["registration"]
    binding = registration["three_way_source_pin"]
    pin_bytes = (root / binding["path"]).read_bytes()
    if sha(pin_bytes) != binding["sha256"]:
        raise ValueError("Local source pin differs from the registered plan")
    pin = json.loads(pin_bytes)
    preparation.require_source_pin_on_main(root, binding["publication_revision"])
    if set(pin.get("controller", {})) != set(preparation.CONTROL_NAMES):
        raise ValueError("Published source pin controller inventory differs from source")
    files = {}
    for name, expected in pin["controller"].items():
        raw = (root / name).read_bytes()
        if sha(raw) != expected:
            raise ValueError("Local controller source differs from its published pin: " + name)
        files[name] = expected
    if (plan.get("registered") is not True or pin.get("study_id") != plan.get("study_id")
            or pin.get("plan_sha256") != sha(canonical(preparation._normalized_plan(plan)))):
        raise ValueError("Local plan is not the registered plan named by its source pin")
    return pin_bytes, pin, files


def input_files(root, plan, config, source_pin_sha):
    items = {}
    registration = plan["registration"]
    relative_names = [registration["preceding_current_c"]["path"],
                      registration["three_way_source_pin"]["path"],
                      "experiments/packing-three-way-2048-replication/design.json"]
    for binding in registration["qualifications"].values():
        relative_names.extend((binding["summary_path"], binding["pin_path"], binding["manifest_path"]))
    for relative in relative_names:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError("A pinned input is missing or unsafe: " + relative)
        items[str((Path(config["remote"]["lab"]) / relative).as_posix())] = sha(path.read_bytes())
    for evidence in plan.get("selection_evidence", []):
        relative = evidence["path"]
        path = root / relative
        if path.is_symlink() or not path.is_file() or sha(path.read_bytes()) != evidence["sha256"]:
            raise ValueError("The published selection evidence is missing or differs: " + relative)
        items[str((Path(config["remote"]["lab"]) / relative).as_posix())] = evidence["sha256"]
    ext = config["remote"]["extension"]
    expected_ext = next(iter(registration["qualifications"].values()))["extension_sha256"]
    items[ext] = expected_ext
    # Bind exact pilot/timing artifacts when timing starts; source pin hash is
    # carried separately because it also appears in unit records.
    del source_pin_sha
    return items


def key(mode, pool, seed):
    return "pilot-s%d" % seed if mode == "pilot" else "timing-p%d-s%d" % (pool, seed)


def jobs(plan, stage):
    if stage == "pilot":
        return [("pilot", None, plan["pilot"]["seed"])]
    if stage != "timing":
        raise ValueError("Unknown three-way campaign stage")
    return [("timing", pool, seed) for seed in plan["timing"]["seeds"]
            for pool in plan["timing"]["orders"][str(seed)]["pool_order"]]


def request_for(plan, config, config_hash, source_files, inputs, stage, pool, seed, binding_hash, attempt):
    remote = config["remote"]
    mode = stage
    output = (PurePosixPath(remote["qualification_root"]) / plan["study_id"] / mode / key(mode, pool, seed)
              / "record.json")
    timing_pin = None
    if mode == "timing":
        timing_pin = str(PurePosixPath(remote["lab"]) / plan["registration"]["timing_pin_path"])
    env = config["environment"]
    return dict(schema_version=1, study_id=plan["study_id"], mode=mode, pool=pool, seed=seed,
                config_sha256=config_hash, binding_sha256=binding_hash,
                attempt_id=attempt, lab=remote["lab"], python=str(PurePosixPath(remote["primary_prefix"]) / "bin/python"),
                extension=remote["extension"], qualification_root=remote["qualification_root"],
                unit_dir=str(output.parent), output=str(output), timing_pin=timing_pin,
                outer_timeout_seconds=plan["lifecycle"]["maximum_unit_seconds"] + plan["lifecycle"]["cleanup_grace_seconds"] + 10,
                max_archive=MAX_ARCHIVE, max_member=MAX_MEMBER, environment=env,
                source_files=source_files, input_files=inputs)


def config_path_root():
    return Path(__file__).resolve().parents[2]


def unpack(data):
    if len(data) > MAX_ARCHIVE:
        raise ValueError("Transport archive exceeds its compressed size limit")
    files, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts or "\\" in name
                    or str(path) != name or name in files or len(files) >= 256
                    or member.size < 0 or member.size > MAX_MEMBER):
                raise ValueError("Unsafe or oversized transport member")
            if (name not in {"transport.json", "record.json", "cli.stdout", "cli.stderr"}
                    and re.fullmatch(r"record-artifacts/[A-Za-z0-9][A-Za-z0-9._-]{0,190}", name) is None):
                raise ValueError("Unregistered transport member")
            total += member.size
            if total > MAX_ARCHIVE:
                raise ValueError("Expanded transport archive exceeds its size limit")
            stream = archive.extractfile(member)
            content = stream.read(member.size + 1)
            if len(content) != member.size:
                raise ValueError("Truncated archive member")
            files[name] = content
    if not {"transport.json", "cli.stdout", "cli.stderr"}.issubset(files):
        raise ValueError("Transport lacks its public supervisor logs")
    return files


def ssh_unit(request, capture_dir):
    encoded = base64.b64encode(canonical(request)).decode("ascii")
    remote_command = shlex.join([request["python"], "-c", REMOTE_CODE, encoded])
    command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", HOST, remote_command]
    stdout_path, stderr_path = capture_dir / "ssh.stdout.partial", capture_dir / "ssh.stderr.partial"
    with stdout_path.open("xb") as out, stderr_path.open("xb") as err:
        try:
            result = subprocess.run(command, stdout=out, stderr=err,
                                    timeout=request["outer_timeout_seconds"] + 60)
            code, timed_out = result.returncode, False
        except subprocess.TimeoutExpired:
            code, timed_out = None, True
        for stream in (out, err):
            stream.flush()
            os.fsync(stream.fileno())
    return dict(returncode=code, timed_out=timed_out,
                stdout=stdout_path.read_bytes(), stderr=stderr_path.read_bytes())


def validate_record(record, plan, stage, pool, seed, binding_hash, expected_timing_pin_sha=None):
    required = {"study_id": plan["study_id"], "mode": stage, "pool": pool, "seed": seed,
                "supervisor_closed": True, "status": "qualified" if stage == "pilot" else "measured",
                "supervisor_returncode": 0, "gate_passed": True}
    if any(record.get(name) != value for name, value in required.items()):
        raise ValueError("Closed unit record identity or execution gate differs")
    if record.get("plan_sha256") != sha(canonical(plan)):
        raise ValueError("Unit record was produced from another registered plan")
    if record.get("public_proof", {}).get("source_pin_sha256") != plan["registration"]["three_way_source_pin"]["sha256"]:
        raise ValueError("Unit record source pin differs from current registration")
    if stage == "pilot":
        if len(record.get("pilot_conditions", [])) != 9:
            raise ValueError("Successful pilot must retain all nine measured conditions")
        if record.get("timing_pin_sha256") is not None:
            raise ValueError("Pilot must not consume a held-out timing pin")
        for condition in record["pilot_conditions"]:
            if len(condition.get("samples", [])) != 5:
                raise ValueError("Each pilot condition must retain five actual R8 samples")
    else:
        if record.get("timing_pin_sha256") is None or len(record.get("periods", [])) != 6:
            raise ValueError("Timing unit lacks its frozen timing pin or six periods")
        if record["timing_pin_sha256"] != expected_timing_pin_sha:
            raise ValueError("Timing unit used a different frozen TIMING_PIN")
        if any(period.get("telemetry") is None for period in record["periods"]):
            raise ValueError("Timing period must preserve its original telemetry object")
    if not isinstance(record.get("compiled_artifacts"), dict) or not record["compiled_artifacts"]:
        raise ValueError("Successful unit lacks retained compiled artifacts")
    if not binding_hash:
        raise AssertionError("Missing coordinator binding")


def validate_accepted_attempt(attempt, receipt, record, plan, config, binding):
    """Recheck durable transport, request and compiled bytes on resume/publication."""
    attempt = Path(attempt)
    binding_hash = binding["binding_sha256"]
    mode, pool, seed = receipt["mode"], receipt["pool"], receipt["seed"]
    if (receipt.get("phase") != "accepted" or receipt.get("attempt") != attempt.name
            or receipt.get("binding_sha256") != binding_hash
            or receipt.get("execution_status") != "Closed public supervisor record accepted"):
        raise ValueError("Accepted receipt identity or closed status differs")
    request_path = attempt / "request.json"
    transport_path = attempt / "downloaded/transport.json"
    archive_path = attempt / "ssh.stdout.tar.gz.partial"
    ssh_path = attempt / "ssh.json"
    for path in (request_path, transport_path, archive_path, ssh_path):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Accepted attempt lacks a regular durable transport file")
    request = json.loads(request_path.read_bytes())
    expected_request = request_for(
        plan, config, binding["config_sha256"], binding["source_files"], binding["input_files"],
        mode, pool, seed, binding_hash, attempt.name)
    if request != expected_request:
        raise ValueError("Accepted request differs from the reconstructed unit request")
    transport_bytes = transport_path.read_bytes()
    if (request.get("binding_sha256") != binding_hash or request.get("mode") != mode
            or request.get("pool") != pool or request.get("seed") != seed
            or request.get("source_files") != binding["source_files"]
            or request.get("input_files") != binding["input_files"]):
        raise ValueError("Accepted request differs from its frozen campaign binding")
    ssh = json.loads(ssh_path.read_bytes())
    if ssh != {"returncode": 0, "timed_out": False}:
        raise ValueError("Accepted attempt has an unsuccessful or uncertain SSH status")
    transport = json.loads(transport_bytes)
    expected_transport = dict(schema_version=1, cli_returncode=0, timed_out=False,
                              mode=mode, pool=pool, seed=seed, binding_sha256=binding_hash,
                              remote_record_path=request.get("output"),
                              source_files=binding["source_files"], input_files=binding["input_files"],
                              public_supervisor_environment=request.get("environment"))
    if any(transport.get(name) != value for name, value in expected_transport.items()):
        raise ValueError("Accepted remote transport differs from its frozen request")
    if sha(transport_bytes) != receipt.get("transport_sha256"):
        raise ValueError("Accepted transport JSON differs from its receipt hash")
    archived = unpack(archive_path.read_bytes())
    downloads = attempt / "downloaded"
    if downloads.is_symlink() or not downloads.is_dir():
        raise ValueError("Accepted downloaded evidence directory is missing or unsafe")
    expected_names = {"transport.json", "record.json", "cli.stdout", "cli.stderr"}
    record_path = downloads / "record.json"
    if (record_path.is_symlink() or not record_path.is_file()
            or sha(record_path.read_bytes()) != receipt.get("record_sha256")
            or json.loads(record_path.read_bytes()) != record):
        raise ValueError("Accepted downloaded record differs from its receipt or canonical record")
    artifacts = record.get("compiled_artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Accepted record lacks compiled artifacts")
    for name, descriptor in artifacts.items():
        if (not isinstance(name, str) or Path(name).name != name or name in ("", ".", "..")
                or "\\" in name or not isinstance(descriptor, dict)):
            raise ValueError("Accepted record contains an unsafe compiled artifact name")
        expected_names.add("record-artifacts/" + name)
        path = downloads / "record-artifacts" / name
        if path.is_symlink() or not path.is_file() or sha(path.read_bytes()) != descriptor.get("sha256"):
            raise ValueError("Accepted compiled artifact differs from its recorded hash: " + name)
    if set(archived) != expected_names:
        raise ValueError("Accepted SSH archive has missing or unexpected transport members")
    actual_downloads = {path.relative_to(downloads).as_posix()
                        for path in downloads.rglob("*") if path.is_file()}
    if actual_downloads != expected_names:
        raise ValueError("Accepted download directory has missing or unexpected files")
    for name, data in archived.items():
        path = downloads / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise ValueError("Downloaded file differs from its retained SSH archive: " + name)


def stage_paths(config, stage):
    state = Path(config["local"]["state_dir"]) / stage
    results = Path(config["local"]["results_dir"]) / stage / "records"
    return state, results


def read_completed(plan, config, stage, binding):
    binding_hash = binding["binding_sha256"]
    state, results = stage_paths(config, stage)
    attempts = state / "attempts"
    completed = {}
    if not attempts.exists():
        return completed
    for attempt in sorted(attempts.iterdir()):
        if attempt.is_symlink() or not attempt.is_dir():
            raise ValueError("Unsafe coordinator attempt directory")
        receipt_path = attempt / "receipt.json"
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise ValueError("Attempt lacks a durable receipt; manual review is required before continuing")
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get("binding_sha256") != binding_hash:
            raise ValueError("Attempt belongs to a different immutable campaign binding")
        if receipt.get("phase") == "started":
            raise ValueError("An incomplete remote attempt is preserved; no automatic retry is allowed")
        if receipt.get("phase") != "accepted":
            raise ValueError("Unrecognized attempt receipt state")
        if receipt.get("attempt") != attempt.name:
            raise ValueError("Receipt attempt identity differs from its directory")
        mode, pool, seed = receipt["mode"], receipt["pool"], receipt["seed"]
        if (mode, pool, seed) not in jobs(plan, stage):
            raise ValueError("Receipt names a unit outside the registered campaign grid")
        record_path = results / (key(mode, pool, seed) + ".json")
        if not record_path.is_file() or record_path.is_symlink():
            raise ValueError("Accepted canonical record is missing")
        record = json.loads(record_path.read_bytes())
        if sha(record_path.read_bytes()) != receipt.get("record_sha256"):
            raise ValueError("Accepted canonical record bytes differ from their receipt")
        validate_record(record, plan, mode, pool, seed, binding_hash,
                        binding.get("timing_pin_sha256"))
        validate_accepted_attempt(attempt, receipt, record, plan, config, binding)
        if (mode, pool, seed) in completed:
            raise ValueError("Multiple accepted attempts name the same registered unit")
        completed[(mode, pool, seed)] = record
    return completed


def build_binding(root, plan, config, config_hash, stage):
    """Reconstruct the exact source/input identity used by execution and publication."""
    if stage not in ("pilot", "timing"):
        raise ValueError("Unknown campaign stage")
    source_pin_bytes, source_pin, source_files = controls_from_pin(root, plan)
    inputs = input_files(root, plan, config, sha(source_pin_bytes))
    if stage == "timing":
        pin_path = root / plan["registration"]["timing_pin_path"]
        if not pin_path.is_file() or pin_path.is_symlink():
            raise ValueError("Positive pilot has not yet produced a published timing pin")
        for relative in (plan["registration"]["pilot_record_path"],
                         plan["registration"]["timing_pin_path"]):
            local = root / relative
            if local.is_symlink() or not local.is_file():
                raise ValueError("Published pilot/timing input is missing or unsafe: " + relative)
            inputs[str(PurePosixPath(config["remote"]["lab"]) / relative)] = sha(local.read_bytes())
    binding = dict(study_id=plan["study_id"], stage=stage, plan_sha256=sha(canonical(plan)),
                   source_pin_sha256=sha(source_pin_bytes), config_sha256=config_hash,
                   source_files=source_files, input_files=inputs,
                   gpu_uuid=next(iter(plan["registration"]["qualifications"].values()))["device_uuid"],
                   extension_sha256=next(iter(plan["registration"]["qualifications"].values()))["extension_sha256"])
    if stage == "timing":
        binding["timing_pin_sha256"] = sha((root / plan["registration"]["timing_pin_path"]).read_bytes())
    binding["binding_sha256"] = sha(canonical(binding))
    return binding, source_files, inputs


def run_campaign(stage, config_path, max_units=None):
    if max_units is not None and (type(max_units) is not int or max_units <= 0):
        raise ValueError("--max-units must be a positive integer")
    root = Path(__file__).resolve().parents[2]
    plan = design.load()
    design.require_executable(plan)
    config, config_hash = load_config(config_path, root)
    if stage == "pilot":
        if any((root / rel).exists() for rel in (plan["registration"]["pilot_record_path"],
                                                 plan["registration"]["timing_pin_path"])):
            raise ValueError("Pilot/timing publication already exists; use the registered timing stage")
    binding, source_files, inputs = build_binding(root, plan, config, config_hash, stage)
    binding_hash = binding["binding_sha256"]
    state, result_dir = stage_paths(config, stage)
    with local_lock(Path(config["local"]["state_dir"]) / "coordinator.lock"):
        attempts = state / "attempts"
        state.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        binding_path = state / "binding.json"
        if binding_path.exists():
            if binding_path.is_symlink() or json.loads(binding_path.read_bytes()) != binding:
                raise ValueError("Resume refused because the frozen plan/config/source/input binding changed")
        else:
            write_json(binding_path, binding)
        completed = read_completed(plan, config, stage, binding)
        invocation_units = 0
        for mode, pool, seed in jobs(plan, stage):
            job = (mode, pool, seed)
            if job in completed:
                continue
            if max_units is not None and invocation_units >= max_units:
                break
            unit_key = key(mode, pool, seed)
            attempt = attempts / (unit_key + "-" + str(uuid.uuid4()))
            attempt.mkdir(parents=True)
            receipt = dict(schema_version=1, phase="started", mode=mode, pool=pool, seed=seed,
                           attempt=attempt.name, started_utc=now(), binding_sha256=binding_hash,
                           execution_status="Remote execution remains unconfirmed until a closed supervisor record is accepted")
            write_json(attempt / "receipt.json", receipt)
            request = request_for(plan, config, config_hash, source_files, dict(inputs), stage,
                                  pool, seed, binding_hash, attempt.name)
            write_json(attempt / "request.json", request)
            result = ssh_unit(request, attempt)
            atomic(attempt / "ssh.stdout.tar.gz.partial", result["stdout"])
            atomic(attempt / "ssh.stderr", result["stderr"])
            write_json(attempt / "ssh.json", {"returncode": result["returncode"], "timed_out": result["timed_out"]})
            if result["returncode"] != 0 or result["timed_out"]:
                raise ValueError("SSH/remote outcome is uncertain; preserve this attempt and review before continuing")
            files = unpack(result["stdout"])
            for name, data in files.items():
                path = attempt / "downloaded" / name
                atomic(path, data)
            transport = json.loads(files["transport.json"])
            if transport.get("timed_out") is True or transport.get("cli_returncode") != 0:
                raise ValueError("Remote CLI unit did not succeed (returncode %r, timed_out %r); its raw attempt is retained and will not be retried automatically" % (
                    transport.get("cli_returncode"), transport.get("timed_out")))
            expected_transport = dict(schema_version=1, cli_returncode=0, timed_out=False,
                                      mode=mode, pool=pool, seed=seed, binding_sha256=binding_hash,
                                      remote_record_path=request["output"],
                                      source_files=source_files, input_files=request["input_files"],
                                      public_supervisor_environment=request["environment"])
            if any(transport.get(name) != value for name, value in expected_transport.items()):
                raise ValueError("Remote transport receipt differs from the frozen request")
            if "record.json" not in files:
                raise ValueError("Successful transport omitted its closed unit record")
            record = json.loads(files["record.json"])
            validate_record(record, plan, stage, pool, seed, binding_hash,
                            binding.get("timing_pin_sha256"))
            wanted_files = {"transport.json", "cli.stdout", "cli.stderr", "record.json"}
            wanted_files.update("record-artifacts/" + name for name in record.get("compiled_artifacts", {}))
            if set(files) != wanted_files:
                raise ValueError("Transport contains unexpected or unreferenced evidence files")
            for artifact_name, descriptor in record["compiled_artifacts"].items():
                member = "record-artifacts/" + artifact_name
                if (Path(artifact_name).name != artifact_name or "\\" in artifact_name
                        or member not in files or sha(files[member]) != descriptor.get("sha256")):
                    raise ValueError("Compiled artifact evidence is absent or differs from its record")
            canonical_record = result_dir / (unit_key + ".json")
            if canonical_record.exists():
                raise ValueError("Canonical record already exists; manual review is required")
            atomic(canonical_record, files["record.json"])
            receipt.update(phase="accepted", finished_utc=now(), record_sha256=sha(files["record.json"]),
                           transport_sha256=sha(files["transport.json"]),
                           execution_status="Closed public supervisor record accepted")
            write_json(attempt / "receipt.json", receipt)
            completed[job] = record
            invocation_units += 1
            print(json.dumps(dict(stage=stage, completed=len(completed), total=len(jobs(plan, stage)),
                                  unit=unit_key, record=str(canonical_record), status=record["status"])))
    total_units = len(jobs(plan, stage))
    next_stage = stage if len(completed) < total_units else ("timing-pin" if stage == "pilot" else "analysis")
    return dict(stage=stage, completed_units=len(completed), total_units=total_units,
                units_this_invocation=invocation_units, remaining_units=total_units-len(completed),
                next_stage=next_stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pilot", "timing"):
        command = sub.add_parser(name)
        command.add_argument("--config", type=Path, default=Path(__file__).with_name("campaign-config.json"))
        command.add_argument("--max-units", type=int,
                             help="Stop after this many new accepted units; completed checkpoints are skipped next time")
    args = parser.parse_args(argv)
    result = run_campaign(args.command, args.config, args.max_units)
    print(json.dumps(dict(status="complete", **result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
