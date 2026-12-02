"""Finite local pilot/held-out coordinator. No GPU work runs on the Mac.

The pilot and held-out timing use separate immutable local stage bindings. The
remote public supervisor executes exactly one unit per SSH; there is no remote
queue. This file is part of the pipeline's frozen source-controller map.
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
import signal
import subprocess
import sys
import tarfile
import tempfile
import uuid

import protocol as k

HOST = "traithon-h100"
DATA = PurePosixPath("/root/Data/h100-vllm034-cu126")
LAB = str(DATA / "lab")
PRIMARY = str(DATA / "env")
UPSTREAM_LOCAL_DISK = "/tmp/h100-vllm034-cu126/src/vllm"
MAX_ARCHIVE = 64 * 1024 * 1024
MAX_MEMBER = 16 * 1024 * 1024
EVIDENCE_NAMES = ("source_pin", "pipeline_pin", "build_manifest", "ablation_summary", "matched_audit")

REMOTE_CODE = r'''
import base64, hashlib, json, os, pathlib, signal, subprocess, sys, tarfile, time
q=json.loads(base64.b64decode(sys.argv[1],validate=True));P=pathlib.Path
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
lab=P(q['lab']);unit=P(q['unit_dir']);output=unit/'record.json'
def check():
    for names in ('controller','dependency_controller','source_files'):
        for name,digest in q[names].items():
            if sha(lab/name)!=digest: raise ValueError('Frozen source changed: '+name)
    for path,digest in q['input_files'].items():
        if sha(path)!=digest: raise ValueError('Reviewed input bytes changed: '+path)
check()
qualification=P('/root/Data/h100-vllm034-cu126/qualification')
if qualification.resolve()!=qualification or unit.resolve()!=unit or not unit.is_relative_to(qualification):
    raise ValueError('Remote output is outside the canonical qualification tree')
unit.parent.mkdir(parents=True,exist_ok=True)
if unit.parent.resolve()!=unit.parent: raise ValueError('Remote output ancestor changed')
unit.mkdir()
environment={name:os.environ[name] for name in ('HOME','USER','LOGNAME','LANG','LC_ALL','TMPDIR') if name in os.environ}
environment.update(q['environment'])
command=[q['python'],str(lab/'experiments/process-sampler-diagnostic/cli.py'),'qualify']
for name,path in q['cli_paths'].items(): command+=['--'+name.replace('_','-'),path]
command+=['--mode',q['mode'],'--seed',str(q['seed']),'--output',str(output)]
if q['pool'] is not None: command+=['--pool',str(q['pool'])]
started=time.time();timed_out=False
with (unit/'cli.stdout').open('wb') as out,(unit/'cli.stderr').open('wb') as err:
    child=subprocess.Popen(command,stdout=out,stderr=err,env=environment,close_fds=True,start_new_session=True)
    try: code=child.wait(timeout=q['outer_timeout_seconds'])
    except subprocess.TimeoutExpired:
        timed_out=True
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        code=child.wait(timeout=10)
check()
transport=dict(schema_version=1,cli_returncode=code,timed_out=timed_out,mode=q['mode'],pool=q['pool'],seed=q['seed'],
               started_unix=started,finished_unix=time.time(),remote_record_path=str(output),
               binding_sha256=q['binding_sha256'],input_files=q['input_files'],controller=q['controller'],
               public_supervisor_environment=environment)
(unit/'transport.json').write_text(json.dumps(transport,sort_keys=True)+'\n')
names=['cli.stdout','cli.stderr','transport.json']
if output.exists():names.append('record.json')
artifact_dir=unit/'record-artifacts'
if artifact_dir.exists():
    if artifact_dir.is_symlink() or not artifact_dir.is_dir():raise ValueError('Unsafe artifact directory')
    names+=['record-artifacts/'+path.name for path in sorted(artifact_dir.iterdir())]
total=0
for name in names:
    path=unit/name
    if path.is_symlink() or not path.is_file():raise ValueError('Only regular evidence files may be transported')
    size=path.stat().st_size;total+=size
    if size>q['max_member'] or total>q['max_archive']:raise ValueError('Transport size bound exceeded')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
    for name in names:archive.add(unit/name,arcname=name,recursive=False)
'''


def jobs(plan, stage="timing"):
    if stage == "pilot":
        return [("pilot", None, plan["pilot"]["seed"])]
    if stage != "timing":
        raise ValueError("Unknown local stage")
    return [("timing", pool, seed) for seed in plan["timing"]["heldout_seeds"]
            for pool in plan["timing"]["order_balance"][str(seed)]["pool_order"]]


def key(mode, pool, seed):
    return "pilot-s%d" % seed if mode == "pilot" else "timing-p%d-s%d" % (pool, seed)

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
                    and re.fullmatch(r"record-artifacts/[A-Za-z0-9][A-Za-z0-9._-]{0,190}", name) is None):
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


def load_config(path, root=k.ROOT):
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    exact_keys(config, ("schema_version", "reviewed", "review_url", "host", "local", "remote", "runtime_environment"), "config")
    if (type(config["schema_version"]) is not int or config["schema_version"] != 1 or config["reviewed"] is not True
            or config["host"] != HOST or not str(config["review_url"]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/")):
        raise ValueError("An explicitly reviewed traithon-h100 configuration is required")
    local_names = (*EVIDENCE_NAMES, "source_identity", "timing_pin", "pilot_record", "state_dir", "results_dir")
    exact_keys(config["local"], local_names, "local config")
    for name, value in config["local"].items():
        if name in ("timing_pin", "pilot_record") and value is None:
            continue
        path = Path(clean_text(value, "local " + name))
        if not path.is_absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Local paths must be absolute and inside this checkout")
        config["local"][name] = str(path.resolve())
    local = config["local"]
    if local["state_dir"] == local["results_dir"]:
        raise ValueError("State and scientific output directories must be distinct")
    for name in (*EVIDENCE_NAMES, "source_identity", "timing_pin", "pilot_record"):
        if local[name] is not None and any(Path(local[name]).is_relative_to(Path(local[out])) for out in ("state_dir", "results_dir")):
            raise ValueError("Reviewed inputs must be separate from mutable coordinator outputs")
    remote_names = ("lab", "primary_prefix", "cuda_prefix", "upstream_source", "extension", *EVIDENCE_NAMES, "timing_pin", "output_dir")
    exact_keys(config["remote"], remote_names, "remote config")
    for name, value in config["remote"].items():
        if name == "timing_pin" and value is None:
            continue
        remote_path(value, name)
    remote = config["remote"]
    if remote["lab"] != LAB or remote["primary_prefix"] != PRIMARY:
        raise ValueError("The dedicated lab and primary environment are fixed")
    if (not PurePosixPath(remote["output_dir"]).is_relative_to(DATA / "qualification")
            or remote["output_dir"] == str(DATA / "qualification")):
        raise ValueError("Remote output must be a dedicated qualification child directory")
    if not PurePosixPath(remote["extension"]).name.startswith("_C_stable_libtorch") or not remote["extension"].endswith(".so"):
        raise ValueError("An exact stable-LibTorch ELF path is required")
    if config["runtime_environment"] != expected_environment(remote):
        raise ValueError("Explicit primary/lib-only environment and exact lab Git trust are required")
    if any(isinstance(value, str) and "REPLACE" in value for section in (local, remote) for value in section.values()):
        raise ValueError("Replace all example placeholders before review")
    return config, raw


def git(root, *arguments):
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True, timeout=30).stdout


def prepare_binding(plan, config_path, stage, *, root=k.ROOT):
    """Mac CPU identity binding only; no fake PreparedPipeline is minted here."""
    k.require_registered(plan)
    k.verify_positive_prerequisite(plan, root=root)
    k.validate_native_sampler_proof(plan, root=root)
    config, config_raw = load_config(config_path, root)
    local, remote = config["local"], config["remote"]
    if stage == "timing" and any(local[name] is None for name in ("timing_pin", "pilot_record")):
        raise ValueError("Held-out timing requires a published closed pilot and immutable TIMING_PIN")
    if stage == "timing" and remote["timing_pin"] is None:
        raise ValueError("An explicit remote TIMING_PIN path is required")
    raw = {name: Path(local[name]).read_bytes() for name in (*EVIDENCE_NAMES, "source_identity")}
    own = k.pipeline_pin_identity(plan, Path(local["pipeline_pin"]), root=root)
    ablation_pin, manifest, summary, matched = [json.loads(raw[name]) for name in
                                                ("source_pin", "build_manifest", "ablation_summary", "matched_audit")]
    identity = json.loads(raw["source_identity"])
    identity = identity.get("source_identity", identity)
    registration = plan["registration"]
    expected = dict(source_pin=registration["prior_ablation_source_pin_sha256"],
                    build_manifest=registration["prior_ablation_manifest_sha256"],
                    ablation_summary=registration["prior_ablation_summary_sha256"],
                    matched_audit=registration["matched_predecessor_sha256"])
    if any(k.sha(raw[name]) != digest for name, digest in expected.items()):
        raise ValueError("Reviewed predecessor evidence bytes changed")
    k.validate_positive_ablation_summary(summary, registration)
    if matched != summary["matched_predecessor"] or matched.get("all_matched") is not True:
        raise ValueError("Standalone matched audit differs from the positive reviewed summary")
    publication = git(root, "cat-file", "blob", registration["prior_ablation_publication_revision"] + ":" + registration["prior_ablation_summary_path"])
    if publication != raw["ablation_summary"]:
        raise ValueError("Positive ablation evidence differs from its published Git blob")
    if (ablation_pin["qualification_revision"] != registration["prior_ablation_qualification_revision"]
            or k.sha(k.canonical(ablation_pin["controller"])) != registration["prior_ablation_controller_sha256"]
            or ablation_pin["source_identity_sha256"] != k.sha(k.canonical(identity))
            or manifest["source_identity_sha256"] != ablation_pin["source_identity_sha256"]
            or manifest["extension"]["sha256"] != ablation_pin["extension_sha256"]
            or manifest["extension"]["sha256"] != plan["operator"]["extension_sha256"]):
        raise ValueError("Predecessor source/controller/C-binary binding differs")
    for name, digest in ablation_pin["controller"].items():
        if k.sha((root / name).read_bytes()) != digest:
            raise ValueError("Original ablation controller changed: " + name)
    source_files = {name: descriptor["sha256"] for category in ("candidate", "fixture_origins")
                    for name, descriptor in identity[category]["sources"].items()}
    if any(k.sha((root / name).read_bytes()) != digest for name, digest in source_files.items()):
        raise ValueError("Source-pinned candidate/fixture dependency changed")
    extension = PurePosixPath(manifest["extension"]["path"])
    if not extension.is_absolute():
        extension = PurePosixPath(remote["build_manifest"]).parent / extension
    if str(extension) != remote["extension"]:
        raise ValueError("Configured loading ELF differs from the reviewed manifest")
    old_plan = json.loads((root / "experiments/current-four-physical-qualification/plan.json").read_bytes())
    proof = dict(qualification_revision=ablation_pin["qualification_revision"], pin_sha256=k.sha(raw["source_pin"]),
                 prior_native_summary_sha256=old_plan["registration"]["prior_native_summary_sha256"],
                 prior_current_summary_sha256=old_plan["registration"]["prior_current_summary_sha256"],
                 prior_positive_summary_sha256=old_plan["registration"]["prior_ablation_summary_sha256"],
                 prior_positive_matched_audit_sha256=old_plan["registration"]["prior_ablation_matched_audit_sha256"])
    eligibility = k.sha(k.canonical(dict(summary=k.sha(raw["ablation_summary"]), matched_audit=k.sha(raw["matched_audit"]),
                                        ablation_pin=k.sha(raw["source_pin"]), manifest=k.sha(raw["build_manifest"]),
                                        extension=manifest["extension"]["sha256"], pipeline_pin=k.sha(raw["pipeline_pin"]),
                                        ablation_proof=proof)))
    public_proof = dict(capability_scope='gpu',plan_sha256=k.sha(k.canonical(plan)), eligibility_sha256=eligibility,
                        pipeline_pin_sha256=k.sha(raw["pipeline_pin"]), ablation_pin_sha256=k.sha(raw["source_pin"]),
                        manifest_sha256=k.sha(raw["build_manifest"]), extension_sha256=manifest["extension"]["sha256"],
                        timing_pin_sha256=None,
                        source_identity=identity, manifest=manifest)
    timing = None
    if stage == "timing":
        raw["timing_pin"] = Path(local["timing_pin"]).read_bytes()
        raw["pilot_record"] = Path(local["pilot_record"]).read_bytes()
        timing = k.validate_timing_pin(plan, Path(local["timing_pin"]), eligibility_sha256=eligibility, root=root)
        pin = timing["pin"]
        pilot = json.loads(raw["pilot_record"])
        if (pin["pilot_record_sha256"] != k.sha(raw["pilot_record"])
                or pilot.get("mode") != "pilot" or pilot.get("seed") != plan["pilot"]["seed"]
                or pilot.get("status") != "qualified" or pilot.get("gate_passed") is not True
                or pilot.get("supervisor_closed") is not True or pilot.get("supervisor_returncode") != 0
                or pilot.get("public_proof") != public_proof):
            raise ValueError("Closed published pilot differs from TIMING_PIN or scientific inputs")
        name = pin["pilot_record_path"]
        if not isinstance(name, str) or not name.startswith("results/process-sampler-diagnostic/") or ".." in Path(name).parts:
            raise ValueError("Pilot publication path is unsafe")
        if git(root, "cat-file", "blob", pin["pilot_publication_revision"] + ":" + name) != raw["pilot_record"]:
            raise ValueError("Pilot raw bytes differ from the frozen published Git object")
        public_proof["timing_pin_sha256"] = timing["sha256"]
    if git(root, "config", "--get", "rmsnorm.host").decode().strip() != HOST:
        raise ValueError("Git rmsnorm.host must be the verified traithon-h100 alias")
    binding = dict(schema_version=1, stage=stage, study_id=plan["study_id"], config_sha256=k.sha(config_raw),
                   plan_sha256=own["plan_sha256"], qualification_revision=own["qualification_revision"],
                   controller=own["controller"], dependency_controller=ablation_pin["controller"], source_files=source_files,
                   input_sha256={name: k.sha(data) for name, data in raw.items()}, public_proof=public_proof,
                   coordinator_sha256=k.sha(Path(__file__).read_bytes()), timing=timing)
    binding["binding_sha256"] = k.sha(k.canonical(binding))
    return config, binding, dict(manifest=manifest, identity=identity)


def request_for(plan, config, binding, mode, pool, seed):
    remote = config["remote"]
    paths = {name: remote[name] for name in EVIDENCE_NAMES}
    paths.update(upstream_source=remote["upstream_source"], extension=remote["extension"])
    if mode == "timing":
        paths["timing_pin"] = remote["timing_pin"]
    return dict(lab=LAB, python=PRIMARY + "/bin/python", mode=mode, pool=pool, seed=seed,
                cli_paths=paths, input_files={remote[name]: binding["input_sha256"][name] for name in EVIDENCE_NAMES}
                | ({remote["timing_pin"]: binding["input_sha256"]["timing_pin"]} if mode == "timing" else {}),
                unit_dir=str(PurePosixPath(remote["output_dir"]) / key(mode, pool, seed)),
                controller=binding["controller"], dependency_controller=binding["dependency_controller"],
                source_files=binding["source_files"], binding_sha256=binding["binding_sha256"],
                environment=config["runtime_environment"], outer_timeout_seconds=plan["maximum_unit_seconds"] + plan["cleanup_grace_seconds"] + 30,
                max_member=MAX_MEMBER, max_archive=MAX_ARCHIVE)


def accept_transport(plan, config, binding, evidence, mode, pool, seed, files):
    transport = json.loads(files["transport.json"])
    request = request_for(plan, config, binding, mode, pool, seed)
    expected = dict(schema_version=1, mode=mode, pool=pool, seed=seed, timed_out=False,
                    binding_sha256=binding["binding_sha256"], input_files=request["input_files"],
                    controller=binding["controller"], remote_record_path=request["unit_dir"] + "/record.json")
    if any(k.canonical(transport.get(name)) != k.canonical(value) for name, value in expected.items()):
        raise ValueError("Actual transport identity or timeout differs")
    environment = transport["public_supervisor_environment"]
    if (any(environment.get(name) != value for name, value in config["runtime_environment"].items())
            or not (set(environment) - set(config["runtime_environment"])).issubset({"HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR"})):
        raise ValueError("Actual public-supervisor environment differs")
    code = transport["cli_returncode"]
    if type(code) is not int or code not in (0, 2):
        raise ValueError("Runtime/provenance failure; no automatic retry")
    record = json.loads(files["record.json"])
    fixed = dict(study_id=plan["study_id"], mode=mode, pool=pool, seed=seed, supervisor_closed=True,
                 supervisor_returncode=code, plan_sha256=binding["plan_sha256"], public_proof=binding["public_proof"])
    if any(k.canonical(record.get(name)) != k.canonical(value) for name, value in fixed.items()):
        raise ValueError("Closed record identity/source proof differs")
    wanted = "qualified" if mode == "pilot" else "measured"
    if record.get("status") != (wanted if code == 0 else "numerical_rejection") or record.get("gate_passed") is not (code == 0):
        raise ValueError("Unit status/returncode/numerical gate disagree")
    times = [datetime.fromisoformat(record[name]) for name in ("started_utc", "finished_utc", "supervisor_closed_utc")]
    if any(value.tzinfo is None for value in times) or times != sorted(times):
        raise ValueError("Unit lifecycle timestamps are not ordered/aware")
    # This CPU-only protocol helper validates the host author's exact scientific
    # period/pilot/check-count schema without importing runtime or minting a seal.
    k.validate_completed_record(plan, record, mode=mode, pool=pool, seed=seed,
                                replay_bursts_per_period=None if mode == "pilot" else binding["timing"]["replay_bursts_per_period"])
    if not isinstance(record.get("compiled_artifacts"), dict) or (code == 0 and not record["compiled_artifacts"]):
        raise ValueError("Successful pipeline unit lacks actual compiled-artifact evidence")
    wanted_files = {"transport.json", "cli.stdout", "cli.stderr", "record.json"}
    for name, descriptor in record["compiled_artifacts"].items():
        if Path(name).name != name or name in ("", ".", "..") or "\\" in name:
            raise ValueError("Unsafe compiled artifact filename")
        member = "record-artifacts/" + name
        if descriptor != dict(path=request["unit_dir"] + "/" + member, sha256=k.sha(files[member])):
            raise ValueError("Actual compiled artifact hash/path differs")
        wanted_files.add(member)
    if code==0:
        import sampler_metrics
        raw_artifacts={name:files['record-artifacts/'+name] for name in record['compiled_artifacts']}
        if mode=='pilot':
            blocks=[(condition['backend'],sample) for condition in record['pilot_conditions'] for sample in condition['samples']]
        else:blocks=[(period['backend'],period) for period in record['periods']]
        for backend,block in blocks:
            sampler_metrics.verify_observation(block,backend,record,plan,binding['controller'],binding['public_proof']['pipeline_pin_sha256'],raw_artifacts)
    if set(files) != wanted_files:
        raise ValueError("Unexpected/missing transported evidence file")
    return code, record


def stage_paths(config, stage):
    return Path(config["local"]["state_dir"]) / stage, Path(config["local"]["results_dir"]) / stage / "records"


def resume_records(plan, config, binding, evidence, stage):
    state, canonical_dir = stage_paths(config, stage)
    attempts = state / "attempts"
    if (state / "binding.json").exists():
        if json.loads((state / "binding.json").read_bytes()) != binding:
            raise ValueError("Resume refused: scientific inputs, pins, config or source bytes changed")
    elif attempts.exists() and any(attempts.iterdir()):
        raise ValueError("Ambiguous attempts without their original binding")
    completed = {}
    if attempts.exists():
        for directory in sorted(attempts.iterdir()):
            if directory.is_symlink() or not directory.is_dir() or not (directory / "receipt.json").is_file():
                raise ValueError("Ambiguous attempt without a durable closing receipt")
            receipt = json.loads((directory / "receipt.json").read_bytes())
            if receipt.get("phase") != "accepted" or receipt.get("binding_sha256") != binding["binding_sha256"]:
                raise ValueError("Failed/interrupted/uncertain attempt is preserved; no automatic retry")
            job = receipt["mode"], receipt["pool"], receipt["seed"]
            if job not in jobs(plan, stage) or job in completed:
                raise ValueError("Duplicate or unregistered accepted unit")
            exact_keys(receipt["transport_sha256"], ("request.json", "ssh.json", "ssh.stdout.tar.gz", "ssh.stderr"), "transport hash inventory")
            for name, digest in receipt["transport_sha256"].items():
                if k.sha((directory / name).read_bytes()) != digest:
                    raise ValueError("Original transport bytes changed")
            if (json.loads((directory / "request.json").read_bytes()) != request_for(plan, config, binding, *job)
                    or json.loads((directory / "ssh.json").read_bytes()) != {"returncode": 0, "timed_out": False}):
                raise ValueError("Original successful request/status changed")
            files = unpack((directory / "ssh.stdout.tar.gz").read_bytes())
            code, record = accept_transport(plan, config, binding, evidence, *job, files)
            if receipt["files_sha256"] != {name: k.sha(data) for name, data in files.items()} or receipt["cli_returncode"] != code:
                raise ValueError("Accepted receipt or extracted inventory changed")
            for name, data in files.items():
                path = directory / "downloaded" / name
                if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                    raise ValueError("Accepted extracted evidence missing or changed")
            canonical = canonical_dir / (key(*job) + ".json")
            if canonical.is_symlink() or not canonical.is_file() or canonical.read_bytes() != files["record.json"]:
                raise ValueError("Accepted canonical record missing or changed")
            completed[job] = record
    expected_files = {key(*job) + ".json" for job in completed}
    if canonical_dir.exists() and {path.name for path in canonical_dir.iterdir()} != expected_files:
        raise ValueError("Unreferenced canonical record; review required before any launch")
    return completed


@contextmanager
def coordinator_signals():
    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    previous = {number: signal.getsignal(number) for number in signals}
    stopping = False
    def interrupted(number, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise InterruptedError("Local coordinator received " + signal.Signals(number).name + "; remote progress remains unconfirmed")
    try:
        for number in signals:
            signal.signal(number, interrupted)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def run_campaign(plan, config_path, stage="timing", *, prepare=prepare_binding, runner=ssh_unit):
    k.require_registered(plan)  # First: false draft never parses config or writes state.
    config, binding, evidence = prepare(plan, config_path, stage)
    state, canonical_dir = stage_paths(config, stage)
    with local_lock(Path(config["local"]["state_dir"])), coordinator_signals():
        completed = resume_records(plan, config, binding, evidence, stage)
        if any(record["status"] == "numerical_rejection" for record in completed.values()):
            return dict(state="numerical_rejection", completed_units=len(completed), next_unit_started=False), 2
        if not (state / "binding.json").exists():
            write_json(state / "binding.json", binding)
        for job in jobs(plan, stage):
            if job in completed:
                continue
            if (Path(config["local"]["state_dir"]) / "PAUSED").exists():
                return dict(state="paused", completed_units=len(completed)), 0
            mode, pool, seed = job
            attempt = state / "attempts" / (key(*job) + "-" + str(uuid.uuid4()))
            attempt.mkdir(parents=True)
            receipt = dict(schema_version=1, phase="started", mode=mode, pool=pool, seed=seed,
                           started_utc=now(), binding_sha256=binding["binding_sha256"], attempt=attempt.name,
                           execution_status="Unconfirmed until actual closed public-supervisor record is fetched")
            write_json(attempt / "receipt.json", receipt)
            try:
                request = request_for(plan, config, binding, *job)
                write_json(attempt / "request.json", request)
                result = runner(request, config, capture_dir=attempt)
                atomic(attempt / "ssh.stdout.tar.gz", result["stdout"])
                atomic(attempt / "ssh.stderr", result["stderr"])
                write_json(attempt / "ssh.json", {name: result[name] for name in ("returncode", "timed_out")})
                for name in ("ssh.stdout.partial", "ssh.stderr.partial"):
                    (attempt / name).unlink(missing_ok=True)
                if result["returncode"] != 0 or result["timed_out"]:
                    raise ValueError("SSH/transport failure; preserve uncertain remote progress without retry")
                files = unpack(result["stdout"])
                for name, data in files.items():
                    atomic(attempt / "downloaded" / name, data)
                code, record = accept_transport(plan, config, binding, evidence, *job, files)
                destination = canonical_dir / (key(*job) + ".json")
                if destination.exists():
                    raise ValueError("Unexpected existing canonical record; preserve both histories")
                atomic(destination, files["record.json"])
                receipt.update(phase="accepted", finished_utc=now(), cli_returncode=code, outcome=record["status"],
                               files_sha256={name: k.sha(data) for name, data in files.items()},
                               transport_sha256={name: k.sha((attempt / name).read_bytes()) for name in
                                                 ("request.json", "ssh.json", "ssh.stdout.tar.gz", "ssh.stderr")},
                               execution_status="Public supervisor closed; actual record and artifacts retained")
                write_json(attempt / "receipt.json", receipt)
                completed[job] = record
                if code == 2:
                    return dict(state="numerical_rejection", completed_units=len(completed), next_unit_started=False), 2
            except BaseException as exc:
                # An interrupt after the closing rename must not overwrite an
                # already durable accepted receipt and turn known data ambiguous.
                durable = json.loads((attempt / "receipt.json").read_bytes())
                if durable.get("phase") != "accepted":
                    receipt.update(phase="aborted", finished_utc=now(), error=type(exc).__name__ + ": " + str(exc))
                    write_json(attempt / "receipt.json", receipt)
                raise
        return dict(state="complete", stage=stage, completed_units=len(completed),
                    scope="Closed pilot" if stage == "pilot" else "Closed fixed-work timing units"), 0


def local_status(plan, config):
    root = Path(config["local"]["state_dir"])
    stages = {}
    for stage in ("pilot", "timing"):
        state, _ = stage_paths(config, stage)
        receipts = []
        directories = list((state / "attempts").glob("*"))
        for path in sorted((state / "attempts").glob("*/receipt.json")):
            value = json.loads(path.read_bytes())
            receipts.append({name: value.get(name) for name in ("attempt", "phase", "mode", "pool", "seed", "outcome", "error")})
        accepted = sum(value["phase"] == "accepted" for value in receipts)
        uncertain = len(directories) != len(receipts) or any(value["phase"] != "accepted" for value in receipts)
        negative = any(value["outcome"] == "numerical_rejection" for value in receipts)
        status = "review_required" if uncertain else "numerical_rejection" if negative else "complete" if accepted == len(jobs(plan, stage)) else "paused" if (root / "PAUSED").exists() else "idle"
        stages[stage] = dict(state=status, accepted_receipts=accepted, planned_units=len(jobs(plan, stage)), receipts=receipts)
    return dict(registered=plan["registered"], stages=stages,
                scope="Local receipt status only; no remote query or scientific revalidation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "status", "pause", "resume", "pilot", "run"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        plan = k.load_plan()
        if args.run or args.pilot:
            k.require_registered(plan)
            if args.config is None:
                raise ValueError("--config is required")
            result, code = run_campaign(plan, args.config, "pilot" if args.pilot else "timing")
            print(json.dumps(result, indent=2))
            return code
        if args.dry_run:
            if args.config is not None:
                load_config(args.config)
            print(json.dumps(dict(state="cpu_only_design", registered=plan["registered"], no_ssh=True,
                                  pilot_jobs=[dict(mode=mode, pool=pool, seed=seed) for mode, pool, seed in jobs(plan, "pilot")],
                                  heldout_jobs=[dict(mode=mode, pool=pool, seed=seed) for mode, pool, seed in jobs(plan)]), indent=2))
            return 0
        if args.config is None:
            raise ValueError("--config is required for local status/pause/resume")
        config, _ = load_config(args.config)
        root = Path(config["local"]["state_dir"])
        if args.pause:
            write_json(root / "PAUSED", dict(requested_utc=now(), scope="Pause after current atomic unit; no remote command"))
        elif args.resume:
            (root / "PAUSED").unlink(missing_ok=True)
        print(json.dumps(local_status(plan, config), indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(dict(state="refused", type=type(exc).__name__, reason=str(exc))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
