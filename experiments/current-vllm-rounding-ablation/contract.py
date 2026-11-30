"""Standard-library source/build/registration gates. This module never queries a GPU."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
UPSTREAM = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
KERNEL_BLOB = "8d6741ddac48371391826b20c88465f307fb7fa3"
CONTROL_NAMES = tuple("experiments/current-vllm-rounding-ablation/" + name for name in
                      ("PLAN.md", "plan.json", "contract.py", "cli.py", "fixtures.py", "qualification.py", "gpu_lock.py", "campaign.py"))
SEMANTICS = {'study_id': 'current-vllm-rounding-ablation-20261201',
 'purpose': 'Matched exact-output arithmetic ablation only; no timing or performance collection',
 'upstream': {'release': 'v0.34.0',
              'revision': '62d4bc3c7e33b1b6c906e233e6af2d3506c482ca',
              'target': '_C_stable_libtorch',
              'kernel_path': 'csrc/layernorm_kernels.cu',
              'kernel_git_blob': '8d6741ddac48371391826b20c88465f307fb7fa3',
              'operator': '_C::fused_add_rms_norm',
              'schema_arguments': ['input', 'residual', 'weight', 'epsilon'],
              'source_kind': 'unmodified_release_extension',
              'helper_git_blob': 'ad9878035d5291509dfe5ea1db9e7f18890c67c5',
              'helper_sha256': '884796f39373847ce44b90fe27492eaad99d0f38e4c01c0d9b01a8ca25db0de7'},
 'candidate': {'revision': 'cd6421b16992a4a783fef5e46beca882c94ab75c',
               'entrypoint': 'late_round_kernel.fused_late_round',
               'sources': {'experiments/rmsnorm-residual/vllm/grouped_kernel.py': {'source_revision': '86988d5a23eba930d29f92610b1b46c10fff9508',
                                                                                   'git_blob': '6f28eb9b3f2dbf22fa9e3a716e3f842a156bb541',
                                                                                   'sha256': 'aac1b46f1e644bf454c05ac47e95cd9118b221085aed9dedae1f40f5aa785c27'},
                           'experiments/rmsnorm-residual/vllm/shuffle_kernel.py': {'source_revision': '86988d5a23eba930d29f92610b1b46c10fff9508',
                                                                                   'git_blob': '41bb405359479ef601a11636b829235e29fa8dc2',
                                                                                   'sha256': 'd6bcff1669b46fea47cee1736012fbb6c62570874ff7e93ff4585bc34159ba71'},
                           'experiments/current-vllm-rounding-ablation/late_round_kernel.py': {'source_revision': 'cd6421b16992a4a783fef5e46beca882c94ab75c',
                                                                                               'git_blob': '46e0d82636d9c7dd20edcf95594cc0874e77cb7f',
                                                                                               'sha256': '245e311be443c21f50f71dd1d16092130912dc0c0f934c78997da564386e7181'}}},
 'fixture_origins': {'revision': '86988d5a23eba930d29f92610b1b46c10fff9508',
                     'sources': {'experiments/rmsnorm-residual/check.py': {'git_blob': '405f4318326d60daa2a20814721ccd7086fa96a9',
                                                                           'sha256': '06fc94defcc7b4223a1675db0f5eadff52215236681922c9890a1b5112d5a7df',
                                                                           'source_revision': '86988d5a23eba930d29f92610b1b46c10fff9508'},
                                 'experiments/rmsnorm-residual/vllm/run.py': {'git_blob': '74c2e94215d14b3633f2bb97e3d6e321a82053d6',
                                                                              'sha256': '8495521eb03e0a2da6a8321ce74c99dc97e441b38e8553fc2e7320f2b90a7f5f',
                                                                              'source_revision': '86988d5a23eba930d29f92610b1b46c10fff9508'}}},
 'rows': [256, 512, 1024, 2048],
 'width': 4096,
 'dtype': 'bfloat16',
 'epsilon': 1e-06,
 'seeds': [6500, 6501, 6700, 6701],
 'fixtures': ['random',
              'zero_rows',
              'cancellation',
              'tiny',
              'bf16_ties',
              'bf16_denominator_tie',
              'weight_rounding',
              'signed_zero'],
 'passes_per_fixture': 2,
 'stop_on_first_mismatch': False,
 'maximum_unit_seconds': 300,
 'cleanup_grace_seconds': 30,
 'performance_collection': False,
 'environment': {'torch': '2.14.0+cu126',
                 'torch_cuda': '12.6',
                 'cuda_toolkit_release': '12.9',
                 'gcc_minimum_major': 13,
                 'gpu_name': 'NVIDIA H100 80GB HBM3',
                 'device_count': 1,
                 'compute_capability': [9, 0],
                 'driver': '550.144.03',
                 'cuda_archs': ['9.0'],
                 'batch_invariant': False},
 'dispatch_expectation': {'vector_width': 8,
                          'block_size': 256,
                          'aligned_bf16': True,
                          'proof_required_before_gpu': True},
 'output_gate': {'updated_residual_bit_mismatches': 0,
                 'normalized_output_bit_mismatches': 0,
                 'weight_bit_mismatches': 0,
                 'retain_input_residual_pointers': True,
                 'disjoint_input_residual_weight_buffers': True}}
NATIVE_REVISION = "67a4f8a0fa05a1b6f03451c67e30b89bc9267831"
FIXTURES = ("random", "zero_rows", "cancellation", "tiny", "bf16_ties", "bf16_denominator_tie",
            "weight_rounding", "signed_zero")
ARTIFACTS = ("inventory", "configure_log", "build_log", "nvcc_flags", "linkage", "elf",
             "dispatch_review", "helper_diff", "requirements_snapshot", "fetchcontent")
_VALIDATION_SEAL = object()


@dataclass(frozen=True)
class PreparedQualification:
    identity: dict
    plan_sha256: str
    build_manifest_sha256: str
    extension_sha256: str
    build_state_sha256: str
    _seal: object = field(repr=False)


def require_validation_seal(proof, plan, build):
    if (not isinstance(proof, PreparedQualification) or proof._seal is not _VALIDATION_SEAL
            or proof.plan_sha256 != sha(canonical(plan))
            or proof.build_manifest_sha256 != build.get("manifest_sha256")
            or proof.extension_sha256 != build.get("extension", {}).get("sha256")
            or proof.build_state_sha256 != sha(canonical(build))):
        raise ValueError("Only the internal verified frozen-gate capability may enter runtime imports")
    return dict(proof.identity)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def hex_value(value, size, label):
    if not isinstance(value, str) or re.fullmatch("[a-f0-9]{" + str(size) + "}", value) is None:
        raise ValueError("Invalid " + label)
    return value


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, timeout=30).stdout


def validate_plan(plan):
    for field, expected in SEMANTICS.items():
        if canonical(plan.get(field)) != canonical(expected):
            raise ValueError("Pinned qualification semantic constant differs: " + field)
    if type(plan.get("registered")) is not bool:
        raise ValueError("Registration flag must be an explicit boolean")
    return plan


def load_plan():
    return validate_plan(json.loads((HERE / "plan.json").read_bytes()))


def require_registered(plan):
    if plan.get("registered") is not True:
        raise ValueError("Draft current-vLLM qualification has registered=false; GPU/import path is disabled")
    validate_plan(plan)
    registration = plan["registration"]
    if not re.fullmatch(r"https://github\.com/hyscodebase/h100-rmsnorm-lab/issues/[1-9][0-9]*", str(registration["issue_url"])):
        raise ValueError("A separately registered qualification issue is required")
    hex_value(registration["prior_native_publication_revision"], 40, "prior native publication revision")
    hex_value(registration["prior_native_summary_sha256"], 64, "prior native summary hash")
    if not str(registration["prior_native_review_url"]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/"):
        raise ValueError("A prior native results review link is required")
    for field, size, label in (
            ("prior_current_publication_revision", 40, "prior current qualification publication revision"),
            ("prior_current_summary_sha256", 64, "prior current qualification summary hash"),
            ("prior_current_qualification_revision", 40, "prior current qualification revision")):
        hex_value(registration.get(field), size, label)
    summary_path = registration.get("prior_current_summary_path")
    if (not isinstance(summary_path, str) or not summary_path.startswith("results/")
            or ".." in Path(summary_path).parts or not summary_path.endswith(".json")):
        raise ValueError("A published prior current-qualification summary path is required")
    if not str(registration.get("prior_current_review_url", "")).startswith(
            "https://github.com/hyscodebase/h100-rmsnorm-lab/"):
        raise ValueError("A reviewed prior current-qualification closure link is required")


def local_sources(plan, root=ROOT):
    output = {}
    for category in ("candidate", "fixture_origins"):
        definition = plan[category]
        revision = hex_value(definition["revision"], 40, category + " revision")
        files = {}
        for name, expected in definition["sources"].items():
            source_revision = hex_value(expected.get("source_revision", revision), 40,
                                        category + " source revision")
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError("Missing or unsafe pinned source " + name)
            literal = git(root, "cat-file", "blob", source_revision + ":" + name)
            observed = dict(source_revision=source_revision, git_blob=blob_sha(literal), sha256=sha(literal))
            if observed != expected or path.read_bytes() != literal:
                raise ValueError("Literal Git source or current candidate/fixture bytes differ for " + name)
            files[name] = observed
        output[category] = dict(revision=revision, sources=files)
    return output


def helper_expected_files(source, tracked, plan):
    name = "tools/use_existing_torch.py"
    helper = git(source, "cat-file", "blob", UPSTREAM + ":" + name)
    expected = plan["upstream"]
    if blob_sha(helper) != expected["helper_git_blob"] or sha(helper) != expected["helper_sha256"]:
        raise ValueError("Official dependency helper differs from its pinned literal Git blob")
    names = [name for name in tracked if name == "pyproject.toml"
             or (name.startswith("requirements/") and name.endswith((".txt", ".in")))]
    originals = {name: git(source, "cat-file", "blob", UPSTREAM + ":" + name) for name in names}
    with tempfile.TemporaryDirectory(prefix="vllm-official-helper-CPU-") as temporary:
        scratch = Path(temporary)
        for name, data in originals.items():
            path = scratch / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        helper_path = scratch / "use_existing_torch.py"
        helper_path.write_bytes(helper)
        # Execute only exact pinned stdlib helper bytes on disposable original
        # dependency files. Never execute code from the supplied working checkout.
        subprocess.run([sys.executable, str(helper_path)], cwd=scratch, check=True,
                       capture_output=True, timeout=30,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"})
        transformed = {name: (scratch / name).read_bytes() for name in names}
    return originals, transformed


def upstream_sources(plan, source):
    validate_plan(plan)
    source = source.resolve()
    revision = git(source, "rev-parse", "HEAD").decode().strip()
    if revision != UPSTREAM:
        raise ValueError("Upstream checkout must be exactly the pinned v0.34.0 commit")
    if git(source, "diff", "--cached", "--name-only", "--no-ext-diff", UPSTREAM, "--").strip():
        raise ValueError("Staged upstream changes are outside the default unstaged dependency-helper transformation")
    entries = git(source, "ls-tree", "-r", "-z", UPSTREAM).split(b"\0")
    tracked = {}
    for entry in entries:
        if entry:
            header, raw_name = entry.split(b"\t", 1)
            mode, kind, oid = header.decode().split()
            tracked[raw_name.decode()] = (mode, kind, oid)
    originals, transformed = helper_expected_files(source, tracked, plan)
    checked, changed, observed_helper = {}, [], {}
    for name, (mode, kind, oid) in tracked.items():
        path = source / name
        if kind != "blob":
            raise ValueError("Unsupported upstream tracked object " + name)
        if mode == "120000" and path.is_symlink():
            data = os.fsencode(os.readlink(path))
        elif mode in ("100644", "100755") and path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(source):
            if bool(path.stat().st_mode & stat.S_IXUSR) != (mode == "100755"):
                raise ValueError("Upstream tracked file mode changed outside the official helper: " + name)
            data = path.read_bytes()
        else:
            raise ValueError("Missing or unsupported upstream tracked source " + name)
        if name in originals:
            observed_helper[name] = data
        if blob_sha(data) != oid:
            changed.append(name)
            if name not in transformed or data != transformed[name]:
                raise ValueError("Upstream change is outside the exact official default dependency-helper output: " + name)
        if name.startswith(("csrc/", "cmake/")) or name in ("CMakeLists.txt", "tools/use_existing_torch.py"):
            checked[name] = dict(git_blob=oid, sha256=sha(data))
    if changed and observed_helper != transformed:
        raise ValueError("Partial dependency-helper output is outside the complete official transformation")
    kernel = plan["upstream"]["kernel_path"]
    if (kernel not in checked or checked[kernel]["git_blob"] != KERNEL_BLOB
            or "csrc/torch_bindings.cpp" not in checked or "CMakeLists.txt" not in checked):
        raise ValueError("Required unmodified kernel, bindings or build source is absent")
    if git(source, "ls-files", "--others", "--exclude-standard").strip():
        raise ValueError("Nonignored untracked upstream files are outside the release/build contract")
    extras = git(source, "ls-files", "--others", "-z").split(b"\0")
    for raw in extras:
        if not raw:
            continue
        name = raw.decode()
        allowed = (name.startswith(("build/", "dist/", ".cache/", ".venv/", "venv/"))
                   or "/__pycache__/" in name
                   or (name.startswith("vllm/_C_stable_libtorch") and name.endswith(".so")))
        if not allowed:
            raise ValueError("Ignored untracked source outside legitimate build outputs: " + name)
    diff = git(source, "diff", "--no-ext-diff", "--no-textconv", UPSTREAM, "--")
    return dict(revision=revision, target="_C_stable_libtorch", critical_sources=checked,
                tracked_tree_sha256=sha(canonical({name: oid for name, (_, _, oid) in tracked.items()})),
                checked_tracked_files=len(tracked), helper_mode="default_helper" if changed else "clean",
                helper_changed_files=sorted(changed), helper_worktree_diff_sha256=sha(diff))


def source_identity(plan, upstream, root=ROOT):
    return {**local_sources(plan, root), "upstream": upstream_sources(plan, upstream)}


def checked_artifact(definition, base, name, allow_empty=False):
    if not isinstance(definition, dict) or set(definition) != {"path", "sha256"}:
        raise ValueError("Missing build artifact descriptor " + name)
    digest = hex_value(definition["sha256"], 64, name + " SHA-256")
    path = (base / definition["path"]).resolve()
    if not path.is_file() or (not allow_empty and not path.stat().st_size) or sha(path.read_bytes()) != digest:
        raise ValueError("Missing or changed build artifact " + name)
    return dict(path=str(path), sha256=digest)


def check_build(plan, manifest_path, extension, sources):
    validate_plan(plan)
    data = manifest_path.read_bytes()
    manifest = json.loads(data)
    extension = extension.resolve()
    identity = manifest["upstream"]
    if (manifest["schema_version"] != 1 or manifest["build_kind"] != "unmodified_vllm_extension"
            or identity != {"revision": UPSTREAM, "target": "_C_stable_libtorch"}
            or manifest["source_identity_sha256"] != sha(canonical(sources))):
        raise ValueError("Build manifest source identity, target or build kind differs")
    descriptor = checked_artifact(manifest["extension"], manifest_path.parent, "extension")
    if (Path(descriptor["path"]) != extension or not extension.name.startswith("_C_stable_libtorch")
            or not extension.name.endswith(".so") or extension.read_bytes()[:4] != b"\x7fELF"):
        raise ValueError("Required extension path is not the pinned stable LibTorch ELF")
    software, toolchain, gpu = manifest["software"], manifest["toolchain"], manifest["gpu"]
    wanted = plan["environment"]
    if (software["torch"] != wanted["torch"] or software["torch_cuda"] != wanted["torch_cuda"]
            or not re.fullmatch(r"3\.(11|12|13|14)\.\d+", str(software["python"]))
            or not isinstance(software["triton"], str) or not software["triton"]):
        raise ValueError("Build manifest software lane differs from Torch 2.14.0+cu126")
    if (toolchain["nvcc_release"] != wanted["cuda_toolkit_release"]
            or type(toolchain["gcc_major"]) is not int or toolchain["gcc_major"] < wanted["gcc_minimum_major"]
            or toolchain["cuda_archs"] != ["9.0"] or toolchain["batch_invariant"] is not False
            or any(not isinstance(toolchain.get(field), str) or not toolchain[field]
                   for field in ("nvcc_version", "cxx_version", "cmake_version", "ninja_version", "cub_version"))):
        raise ValueError("Build manifest compiler, SM90 or batch-invariant configuration differs")
    if (gpu["name"] != wanted["gpu_name"] or gpu["driver"] != wanted["driver"]
            or gpu["device_count"] != 1 or gpu["compute_capability"] != [9, 0]
            or not re.fullmatch(r"GPU-[a-fA-F0-9-]+", str(gpu["uuid"]))
            or type(gpu["total_memory_bytes"]) is not int or gpu["total_memory_bytes"] < 79_000_000_000):
        raise ValueError("Build manifest requires the specified single H100 identity")
    if manifest["dispatch_expectation"] != plan["dispatch_expectation"]:
        raise ValueError("Build manifest reviewed dispatch expectation differs")
    artifacts = {name: checked_artifact(manifest["artifacts"][name], manifest_path.parent, name,
                                        allow_empty=name == "helper_diff") for name in ARTIFACTS}
    if artifacts["helper_diff"]["sha256"] != sources["upstream"]["helper_worktree_diff_sha256"]:
        raise ValueError("Preserved helper diff differs from the exact upstream worktree diff")
    for name in ("ptx", "sass"):
        if name in manifest["artifacts"]:
            artifacts[name] = checked_artifact(manifest["artifacts"][name], manifest_path.parent, name)
        elif not isinstance(manifest.get(name + "_unavailable_reason"), str) or not manifest[name + "_unavailable_reason"]:
            raise ValueError("Record extracted " + name + " or its unavailable reason")
    return dict(manifest=manifest, manifest_sha256=sha(data), extension=descriptor, artifacts=artifacts)


def validate_native_closure(summary):
    exact = {"timing_units": 16, "registered_timing_units": 16, "qualification_units": 4,
             "registered_qualification_units": 4, "complete_arm_sets": 4, "registered_arm_sets": 4}
    if (summary.get("registered") is not True or summary.get("state") != "complete"
            or any(type(summary.get(name)) is not int or summary[name] != value for name, value in exact.items())
            or summary.get("campaign_revision") != NATIVE_REVISION
            or summary.get("observed_controller_counts") != {NATIVE_REVISION: 20}
            or type(summary.get("observed_controller_counts", {}).get(NATIVE_REVISION)) is not int
            or summary.get("historical_revision") != SEMANTICS["fixture_origins"]["revision"]
            or summary.get("observation_profile") != "window_only"
            or summary.get("primary_cpu_scope") != "historical_collect_window"
            or summary.get("missing_units") != [] or summary.get("failed_units") != []):
        raise ValueError("Prior native finite campaign closure does not match its exact registered source/matrix")
    return summary


def validate_prior_current_closure(summary, registration):
    """Require the exact completed negative source qualification before this ablation."""
    counts = summary.get("counts", {})
    expected_counts = {
        "first_pass_fixture_comparisons": 64,
        "matched_recheck_comparisons": 64,
        "paired_comparisons_including_rechecks": 128,
        "baseline_operator_invocations": 128,
        "candidate_operator_invocations": 128,
        "combined_norm_operator_invocations": 256,
    }
    source = summary.get("source", {})
    if (summary.get("schema_version") != 1
            or summary.get("study_id") != "current-vllm-qualification-20261201"
            or summary.get("dataset_state") != "complete"
            or summary.get("registered") is not True
            or type(summary.get("registered_units")) is not int or summary["registered_units"] != 8
            or type(summary.get("observed_units")) is not int or summary["observed_units"] != 8
            or summary.get("qualification_passed") is not False
            or summary.get("unit_outcomes") != {"numerical_rejection": 8}
            or summary.get("performance_collection") is not False
            or any(type(counts.get(name)) is not int or counts[name] != value
                   for name, value in expected_counts.items())
            or source.get("qualification_revision") != registration["prior_current_qualification_revision"]
            or source.get("upstream_revision") != UPSTREAM
            or source.get("candidate_revision") != SEMANTICS["fixture_origins"]["revision"]
            or re.fullmatch(r"[a-f0-9]{64}", str(source.get("manifest_sha256"))) is None
            or re.fullmatch(r"[a-f0-9]{64}", str(source.get("extension_sha256"))) is None
            or summary.get("repeated_pass_agreement", {}).get("paired_cases") != 64
            or summary.get("repeated_pass_agreement", {}).get("all_pairs_identical") is not True
            or summary.get("repeated_pass_agreement", {}).get("matching_cases") != {
                "mismatch_counts": 64, "first_differences": 64,
                "baseline_output_hashes": 64, "candidate_output_hashes": 64,
                "candidate_cubin_hashes": 64}):
        raise ValueError("Prior current qualification is not the completed registered negative closure")
    expected_units = {(rows, seed) for rows in (256, 512, 1024, 2048) for seed in (6500, 6501)}
    units = summary.get("units")
    if not isinstance(units, list) or len(units) != 8:
        raise ValueError("Prior current qualification unit matrix is incomplete")
    observed = set()
    for unit in units:
        key = (unit.get("rows"), unit.get("seed"))
        if (type(unit.get("rows")) is not int or type(unit.get("seed")) is not int
                or key not in expected_units or key in observed
                or unit.get("status") != "numerical_rejection" or unit.get("gate_passed") is not False
                or unit.get("supervisor_closed") is not True
                or type(unit.get("supervisor_returncode")) is not int or unit["supervisor_returncode"] != 2
                or type(unit.get("baseline_call_count")) is not int or unit["baseline_call_count"] != 16
                or type(unit.get("candidate_call_count")) is not int or unit["candidate_call_count"] != 16):
            raise ValueError("Prior current qualification contains an incomplete or non-negative unit")
        observed.add(key)
    if observed != expected_units:
        raise ValueError("Prior current qualification row/seed matrix differs")
    return summary


def prior_current_closure(plan, root=ROOT):
    registration = plan["registration"]
    name = registration["prior_current_summary_path"]
    publication = hex_value(registration["prior_current_publication_revision"], 40,
                            "prior current qualification publication revision")
    data = git(root, "cat-file", "blob", publication + ":" + name)
    if sha(data) != registration["prior_current_summary_sha256"] or (root / name).read_bytes() != data:
        raise ValueError("Prior current qualification summary differs from its reviewed publication")
    validate_prior_current_closure(json.loads(data), registration)
    return data


def frozen_gate(plan, pin_path, build, sources, root=ROOT):
    require_registered(plan)
    pin = json.loads(pin_path.read_bytes())
    revision = hex_value(pin["qualification_revision"], 40, "qualification source revision")
    if (pin["study_id"] != plan["study_id"] or pin["upstream_revision"] != UPSTREAM
            or pin["build_manifest_sha256"] != build["manifest_sha256"]
            or pin["extension_sha256"] != build["extension"]["sha256"]
            or pin["source_identity_sha256"] != sha(canonical(sources))
            or set(pin["controller"]) != set(CONTROL_NAMES)):
        raise ValueError("Qualification source pin/build identity differs")
    for name, expected in pin["controller"].items():
        literal = git(root, "cat-file", "blob", revision + ":" + name)
        if sha(literal) != expected or (root / name).read_bytes() != literal:
            raise ValueError("Qualification controller differs from its frozen Git source " + name)
    registration = plan["registration"]
    name = "results/wait-replay-factorial/summary.json"
    native = git(root, "cat-file", "blob", registration["prior_native_publication_revision"] + ":" + name)
    if sha(native) != registration["prior_native_summary_sha256"] or (root / name).read_bytes() != native:
        raise ValueError("Prior native closure evidence differs from reviewed publication")
    validate_native_closure(json.loads(native))
    current = prior_current_closure(plan, root)
    identity = dict(qualification_revision=revision, pin_sha256=sha(pin_path.read_bytes()),
                    prior_native_summary_sha256=sha(native), prior_current_summary_sha256=sha(current))
    return PreparedQualification(identity=MappingProxyType(identity), plan_sha256=sha(canonical(plan)),
                                 build_manifest_sha256=build["manifest_sha256"],
                                 extension_sha256=build["extension"]["sha256"],
                                 build_state_sha256=sha(canonical(build)), _seal=_VALIDATION_SEAL)
