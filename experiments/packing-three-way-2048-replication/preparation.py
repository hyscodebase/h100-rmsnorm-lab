"""CPU-only evidence gates before any CUDA-capable import or allocation."""
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from types import MappingProxyType
from collections.abc import Mapping


STUDY_ID = "same-output-2048-three-backend-independent-replication-20261203"
UPSTREAM_REVISION = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
EXTENSION_SHA256 = "86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a"
EXPECTED_QUALIFICATIONS = MappingProxyType({
    "four_physical": MappingProxyType({
        "study_id": "current-vllm-four-physical-qualification-20261201",
        "qualification_revision": "25474ebdbd01a0231c170d86dc3f38d459a7d8dc",
        "candidate_revision": "9766027186dec9e42a2f64c794ea8855e804e74e",
        "candidate_cubin_sha256": "495862213228f5dc88854ae3b31d76e86f38dd6f77e0843e368d053b2cf12873",
        "candidate_ptx_sha256": "ac601b1dd41c57f847889a55345f36456d15fd89bb81fe0443a89ae06a3d7410",
        "seeds": (6500, 6501, 6900, 6901),
        "num_warps": 4, "n_regs": 56, "n_spills": 0,
    }),
    "two_physical": MappingProxyType({
        "study_id": "current-vllm-two-physical-qualification-20261201",
        "qualification_revision": "7061e4b508c1daec68ce2c181816c43b7cb55a7e",
        "candidate_revision": "9a1b829706336a721af4bb8de9e1f9a63b2be588",
        "candidate_cubin_sha256": "e2e2085c38de51ed9806b947d8701233e312efc03ac7f8d35c3bd315090b1901",
        "candidate_ptx_sha256": "cdde3042df4206064f0d2401926cc35476941f9afced8eba9bbdadde891bda26",
        "seeds": (6500, 6501, 7500, 7501),
        "num_warps": 2, "n_regs": 96, "n_spills": 0,
    }),
})
EXPECTED_PARENT_PATH = "results/packing-current-c-rows/summary.json"
EXPECTED_PARENT_UNITS = 18
EXPECTED_PARENT_PERIODS = 144
CONTROL_NAMES = (
    "experiments/packing-three-way-2048-replication/PLAN.md",
    "experiments/packing-three-way-2048-replication/design.py",
    "experiments/packing-three-way-2048-replication/protocol.py",
    "experiments/packing-three-way-2048-replication/adapters.py",
    "experiments/packing-three-way-2048-replication/preparation.py",
    "experiments/packing-three-way-2048-replication/controller.py",
    "experiments/packing-three-way-2048-replication/cli.py",
    "experiments/packing-three-way-2048-replication/campaign.py",
    "analysis/packing-three-way-2048-replication/register.py",
    "experiments/packing-three-way-2048-replication/runtime.py",
    "experiments/packing-three-way-2048-replication/runtime_support.py",
    "experiments/packing-three-way-2048-replication/gpu_lock.py",
    "experiments/packing-three-way-2048-replication/graph_metadata.py",
    "experiments/packing-three-way-2048-replication/pair_loader.py",
    "experiments/packing-three-way-2048-replication/reset_views.py",
    "analysis/packing-three-way-2048-replication/pin_timing.py",
)
_SEAL = object()
_HEX64 = re.compile(r"[a-f0-9]{64}\Z")
_HEX40 = re.compile(r"[a-f0-9]{40}\Z")


class PreparationError(ValueError):
    pass


@dataclass(frozen=True)
class PreparedThreeWay:
    """Private process capability; only prepare() may construct a valid seal."""
    plan_sha256: str
    parent_sha256: str
    selection_sha256: str
    source_pin_sha256: str
    qualification_identity_sha256: Mapping
    qualification_controller_hashes: Mapping
    qualified_codegen: Mapping
    expected_source_hashes: Mapping
    manifest: Mapping
    extension_path: str
    timing_bursts: int | None
    timing_pin_sha256: str | None
    root_path: str
    _seal: object = field(repr=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hex(value, pattern, label):
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise PreparationError("Invalid " + label)
    return value


def _safe_relative(value, label):
    if not isinstance(value, str):
        raise PreparationError("Invalid " + label + " path")
    path = PurePosixPath(value)
    if (path.is_absolute() or ".." in path.parts or str(path) != value or "\\" in value
            or any(ord(char) < 32 for char in value)):
        raise PreparationError("Unsafe " + label + " path")
    return path


def _read_root_file(root, relative, label):
    root = Path(root).resolve()
    rel = _safe_relative(relative, label)
    path = root.joinpath(*rel.parts)
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise PreparationError(label + " file is missing") from exc
    if not resolved.is_relative_to(root) or any(part.is_symlink() for part in (path, *path.parents) if part != root):
        raise PreparationError("Unsafe " + label + " symlink")
    if not resolved.is_file():
        raise PreparationError(label + " is not a regular file")
    return resolved.read_bytes()


def validate_parent_summary_bytes(summary_bytes, expected_sha256, published_summary_bytes, retained_inputs):
    """Authenticate complete 18/144 parent summary and every retained input byte."""
    _hex(expected_sha256, _HEX64, "preceding summary SHA256")
    if sha(summary_bytes) != expected_sha256 or published_summary_bytes != summary_bytes:
        raise PreparationError("Preceding current-C summary differs from its reviewed publication bytes")
    try:
        summary = json.loads(summary_bytes)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PreparationError("Preceding current-C summary is not valid JSON") from exc
    if (summary.get("study_id") != "paired-512-2048-four-current-c-20261202"
            or summary.get("dataset_state") != "complete" or summary.get("registered") is not True
            or summary.get("timing_state") != "complete"
            or summary.get("registered_timing_units") != EXPECTED_PARENT_UNITS
            or summary.get("successful_timing_units") != EXPECTED_PARENT_UNITS
            or summary.get("registered_periods") != EXPECTED_PARENT_PERIODS
            or summary.get("observed_admitted_periods") != EXPECTED_PARENT_PERIODS):
        raise PreparationError("Preceding current-C cohort is not the complete registered 18/144 closure")
    inventory = summary.get("inputs_sha256")
    if not isinstance(inventory, dict) or not inventory or set(retained_inputs) != set(inventory):
        raise PreparationError("Complete retained parent inventory is missing or differs")
    for relative, digest in inventory.items():
        _safe_relative(relative, "retained parent input")
        _hex(digest, _HEX64, "retained parent input hash")
        if not isinstance(retained_inputs[relative], bytes) or sha(retained_inputs[relative]) != digest:
            raise PreparationError("Retained parent input bytes differ: " + relative)
    return MappingProxyType({"summary_sha256": expected_sha256,
                             "closed_units": EXPECTED_PARENT_UNITS,
                             "periods": EXPECTED_PARENT_PERIODS,
                             "retained_input_count": len(inventory)})


def validate_qualification_package(kind, expected, summary_bytes, pin_bytes, manifest_bytes,
                                   extension_bytes, published_summary_bytes, published_pin_bytes,
                                   controller_bytes):
    """Check one positive qualification's published summary/pin/build closure."""
    if kind not in EXPECTED_QUALIFICATIONS:
        raise PreparationError("Unknown qualification role")
    spec = EXPECTED_QUALIFICATIONS[kind]
    required_expected = {"summary_sha256", "pin_sha256", "manifest_sha256", "extension_sha256",
                         "summary_publication_revision", "pin_publication_revision",
                         "device_uuid", "driver"}
    if not isinstance(expected, Mapping) or set(expected) != required_expected:
        raise PreparationError("Incomplete expected qualification publication/build bindings")
    for name in ("summary_sha256", "pin_sha256", "manifest_sha256", "extension_sha256"):
        _hex(expected[name], _HEX64, name)
    for name in ("summary_publication_revision", "pin_publication_revision"):
        _hex(expected[name], _HEX40, name)
    for observed, expected_digest, label in (
            (summary_bytes, expected["summary_sha256"], "summary"),
            (pin_bytes, expected["pin_sha256"], "source pin"),
            (manifest_bytes, expected["manifest_sha256"], "build manifest"),
            (extension_bytes, expected["extension_sha256"], "C++ ELF")):
        if not isinstance(observed, bytes) or sha(observed) != expected_digest:
            raise PreparationError("Qualified " + label + " bytes differ from published binding")
    if summary_bytes != published_summary_bytes or pin_bytes != published_pin_bytes:
        raise PreparationError("Qualification summary or source pin differs from publication bytes")
    if expected["extension_sha256"] != EXTENSION_SHA256:
        raise PreparationError("Qualification ELF differs from the fixed C++ operator")
    try:
        summary, pin, manifest = (json.loads(summary_bytes), json.loads(pin_bytes), json.loads(manifest_bytes))
    except (TypeError, json.JSONDecodeError) as exc:
        raise PreparationError("Qualification evidence contains invalid JSON") from exc
    return validate_qualification_metadata(kind, expected, summary, pin, manifest, controller_bytes)


def validate_qualification_metadata(kind, expected, summary, pin, manifest, controller_bytes):
    """Check parsed identities after a caller has authenticated the raw bytes."""
    if kind not in EXPECTED_QUALIFICATIONS:
        raise PreparationError("Unknown qualification role")
    spec = EXPECTED_QUALIFICATIONS[kind]
    required_expected = {"summary_sha256", "pin_sha256", "manifest_sha256", "extension_sha256",
                         "summary_publication_revision", "pin_publication_revision",
                         "device_uuid", "driver"}
    if not isinstance(expected, Mapping) or set(expected) != required_expected:
        raise PreparationError("Incomplete expected qualification metadata bindings")
    for name in ("summary_sha256", "pin_sha256", "manifest_sha256", "extension_sha256"):
        _hex(expected[name], _HEX64, name)
    for name in ("summary_publication_revision", "pin_publication_revision"):
        _hex(expected[name], _HEX40, name)
    if (expected["extension_sha256"] != EXTENSION_SHA256
            or not isinstance(expected["device_uuid"], str) or not expected["device_uuid"]
            or not isinstance(expected["driver"], str) or not expected["driver"]):
        raise PreparationError("Expected qualification device/build identity is invalid")
    if (summary.get("schema_version") != 1 or summary.get("study_id") != spec["study_id"]
            or summary.get("registered") is not True or summary.get("dataset_state") != "complete"
            or summary.get("qualification_passed") is not True
            or summary.get("eligible_for_separate_future_performance_review") is not True
            or summary.get("performance_collection") is not False
            or summary.get("registered_units") != 16 or summary.get("observed_units") != 16
            or summary.get("unit_outcomes") != {"qualified": 16}
            or summary.get("candidate_binary_identities") != [spec["candidate_cubin_sha256"]]):
        raise PreparationError("Qualification is not the complete positive 16-unit closure")
    codegen_rows = summary.get("candidate_codegen_by_unit")
    expected_units = {(rows, seed) for rows in (256, 512, 1024, 2048) for seed in spec["seeds"]}
    observed_units = set()
    if not isinstance(codegen_rows, list) or len(codegen_rows) != 16:
        raise PreparationError("Qualification candidate PTX/cubin evidence must cover all 16 units")
    for row in codegen_rows:
        if not isinstance(row, dict):
            raise PreparationError("Malformed per-unit compiled candidate identity")
        key = (row.get("rows"), row.get("seed"))
        hashes = row.get("artifact_sha256")
        if (key not in expected_units or key in observed_units
                or type(row.get("rows")) is not int or type(row.get("seed")) is not int
                or type(row.get("num_warps")) is not int
                or type(row.get("n_regs")) is not int or type(row.get("n_spills")) is not int
                or row.get("num_warps") != spec["num_warps"]
                or row.get("n_regs") != spec["n_regs"] or row.get("n_spills") != spec["n_spills"]
                or not isinstance(hashes, dict)
                or hashes.get("cubin") != spec["candidate_cubin_sha256"]
                or hashes.get("ptx") != spec["candidate_ptx_sha256"]):
            raise PreparationError("Per-unit Triton PTX/cubin/resource identity differs")
        observed_units.add(key)
    if observed_units != expected_units:
        raise PreparationError("Qualification lacks a complete 16-unit candidate codegen inventory")
    source = summary.get("source")
    controller = pin.get("controller")
    if (not isinstance(source, dict) or not isinstance(controller, dict) or not controller
            or set(controller_bytes) != set(controller) or source.get("controller") != controller):
        raise PreparationError("Qualification controller inventory is incomplete or inconsistent")
    for relative, digest in controller.items():
        _safe_relative(relative, "qualification controller")
        _hex(digest, _HEX64, "qualification controller hash")
        if not isinstance(controller_bytes[relative], bytes) or sha(controller_bytes[relative]) != digest:
            raise PreparationError("Qualification controller source changed: " + relative)
    if (pin.get("study_id") != spec["study_id"]
            or pin.get("qualification_revision") != spec["qualification_revision"]
            or pin.get("upstream_revision") != UPSTREAM_REVISION
            or pin.get("source_identity_sha256") != source.get("source_identity_sha256")
            or manifest.get("source_identity_sha256") != pin.get("source_identity_sha256")
            or pin.get("build_manifest_sha256") != expected["manifest_sha256"]
            or pin.get("extension_sha256") != EXTENSION_SHA256
            or source.get("pin_sha256") != expected["pin_sha256"]
            or source.get("manifest_sha256") != expected["manifest_sha256"]
            or source.get("extension_sha256") != EXTENSION_SHA256
            or source.get("qualification_revision") != spec["qualification_revision"]
            or source.get("candidate_revision") != spec["candidate_revision"]
            or source.get("upstream_revision") != UPSTREAM_REVISION):
        raise PreparationError("Qualification pin, summary, candidate, or build identity differs")
    manifest_extension = manifest.get("extension", {})
    gpu = manifest.get("gpu", {})
    if (manifest_extension.get("sha256") != EXTENSION_SHA256
            or gpu.get("uuid") != expected["device_uuid"] or gpu.get("driver") != expected["driver"]
            or not expected["device_uuid"] or not expected["driver"]):
        raise PreparationError("Qualification build manifest GPU/driver/ELF binding differs")
    identity = {
        "kind": kind, "summary_sha256": expected["summary_sha256"],
        "pin_sha256": expected["pin_sha256"], "manifest_sha256": expected["manifest_sha256"],
        "extension_sha256": EXTENSION_SHA256,
        "qualification_revision": spec["qualification_revision"],
        "source_identity_sha256": pin["source_identity_sha256"],
        "controller": dict(controller), "device_uuid": gpu["uuid"], "driver": gpu["driver"],
        "codegen": {
            "num_warps": spec["num_warps"], "n_regs": spec["n_regs"],
            "n_spills": spec["n_spills"],
            "artifact_sha256": {
                "ptx": spec["candidate_ptx_sha256"],
                "cubin": spec["candidate_cubin_sha256"],
            },
        },
    }
    return MappingProxyType(identity)


def validate_qualification_pair(four_identity, two_identity):
    """Require both qualified treatments to share the same C++ build/device."""
    for value, label in ((four_identity, "four-physical"), (two_identity, "two-physical")):
        if not isinstance(value, Mapping) or value.get("kind") not in EXPECTED_QUALIFICATIONS:
            raise PreparationError("Invalid " + label + " prepared identity")
    for name in ("extension_sha256", "device_uuid", "driver"):
        if four_identity.get(name) != two_identity.get(name):
            raise PreparationError("Four/two qualification " + name + " identities disagree")
    if four_identity.get("kind") != "four_physical" or two_identity.get("kind") != "two_physical":
        raise PreparationError("Qualification identities are bound to the wrong backend roles")
    return True


def _normalized_plan(plan):
    """Remove only the two values needed to publish a pin without a hash cycle."""
    value = copy.deepcopy(dict(plan))
    source_pin = value.get("registration", {}).get("three_way_source_pin")
    if isinstance(source_pin, dict):
        source_pin["sha256"] = None
        source_pin["publication_revision"] = None
    return value


def validate_three_way_source_pin(pin_bytes, published_pin_bytes,
                                  plan_bytes, published_plan_bytes, plan, controller_bytes):
    """Check a published pin against the normalized registration and literal controls."""
    if not isinstance(pin_bytes, bytes) or published_pin_bytes != pin_bytes:
        raise PreparationError("Three-way source pin differs from its published Git object")
    try:
        published_plan = json.loads(published_plan_bytes)
        current_plan = json.loads(plan_bytes)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PreparationError("A published three-way plan is not valid JSON") from exc
    normalized = _normalized_plan(plan)
    if (current_plan != plan or published_plan.get("study_id") != STUDY_ID
            or published_plan.get("registered") is not True
            or _normalized_plan(published_plan) != normalized
            or plan.get("study_id") != STUDY_ID or plan.get("registered") is not True):
        raise PreparationError("Published three-way plan differs outside the normalized pin publication")
    try:
        pin = json.loads(pin_bytes)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PreparationError("Three-way source pin is not valid JSON") from exc
    required = {"schema_version", "study_id", "plan_sha256", "controller",
                "preceding_current_c", "selection_evidence", "qualifications"}
    if not isinstance(pin, dict) or set(pin) != required or pin.get("schema_version") != 1:
        raise PreparationError("Three-way source pin schema is incomplete")
    if (pin["study_id"] != STUDY_ID or pin["plan_sha256"] != sha(canonical(normalized))
            or not isinstance(pin["controller"], dict)
            or set(pin["controller"]) != set(CONTROL_NAMES)
            or set(controller_bytes) != set(CONTROL_NAMES)):
        raise PreparationError("Three-way plan/controller source-pin inventory differs")
    for relative, expected_digest in pin["controller"].items():
        _safe_relative(relative, "three-way controller")
        _hex(expected_digest, _HEX64, "three-way controller hash")
        if not isinstance(controller_bytes[relative], bytes) or sha(controller_bytes[relative]) != expected_digest:
            raise PreparationError("Three-way literal controller changed: " + relative)
    registration = plan.get("registration", {})
    if (pin["preceding_current_c"] != registration.get("preceding_current_c")
            or pin.get("selection_evidence") != registration.get("selection_evidence")
            or pin["qualifications"] != registration.get("qualifications")):
        raise PreparationError("Three-way source pin evidence bindings differ from the plan")
    source_pin_binding = registration.get("three_way_source_pin")
    if (not isinstance(source_pin_binding, Mapping)
            or set(source_pin_binding) != {"path", "sha256", "publication_revision"}):
        raise PreparationError("Three-way source pin publication is not registered in the plan")
    _safe_relative(source_pin_binding["path"], "three-way source pin")
    if source_pin_binding.get("sha256") != sha(pin_bytes):
        raise PreparationError("Three-way source pin hash differs from registered plan")
    _hex(source_pin_binding["publication_revision"], _HEX40, "three-way source pin publication revision")
    return MappingProxyType({"pin_sha256": sha(pin_bytes), "plan_sha256": sha(plan_bytes),
                             "controller_count": len(CONTROL_NAMES)})


def validate_registered_shape(plan, root):
    """Reject incomplete registration schemas and authenticate their local evidence."""
    if not isinstance(plan, Mapping) or plan.get("registered") is not True:
        raise PreparationError("Unregistered prospective prototype: preparation is blocked")
    registration = plan.get("registration")
    if not isinstance(registration, Mapping):
        raise PreparationError("Registered three-way preparation metadata is missing")
    parent = registration.get("preceding_current_c")
    parent_fields = {"path", "publication_revision", "sha256", "complete_units_required", "complete_periods_required"}
    if (not isinstance(parent, Mapping) or set(parent) != parent_fields
            or parent.get("path") != EXPECTED_PARENT_PATH
            or parent.get("complete_units_required") != EXPECTED_PARENT_UNITS
            or parent.get("complete_periods_required") != EXPECTED_PARENT_PERIODS
            or not _HEX40.fullmatch(str(parent.get("publication_revision")))
            or not _HEX64.fullmatch(str(parent.get("sha256")))):
        raise PreparationError("Registered plan lacks an authenticated complete 18/144 current-C parent")
    selection = registration.get("selection_evidence")
    if selection != plan.get("selection_evidence") or not isinstance(selection, list) or len(selection) != 1:
        raise PreparationError("Registered plan lacks the completed prior 2048-row selection evidence")
    evidence = selection[0]
    evidence_fields = {"path", "sha256", "publication_revision", "expected_study_id",
                       "successful_timing_units", "observed_admitted_periods"}
    if not isinstance(evidence, Mapping) or set(evidence) != evidence_fields:
        raise PreparationError("Malformed prior 2048-row selection evidence binding")
    _safe_relative(evidence["path"], "selection evidence")
    _hex(evidence["sha256"], _HEX64, "selection evidence SHA256")
    _hex(evidence["publication_revision"], _HEX40, "selection evidence publication revision")
    selection_bytes = _read_root_file(root, evidence["path"], "selection evidence")
    if sha(selection_bytes) != evidence["sha256"] or _published_file(
            root, evidence["publication_revision"], evidence["path"]) != selection_bytes:
        raise PreparationError("Prior 2048-row selection summary differs from its publication")
    selection_summary = json.loads(selection_bytes)
    if (selection_summary.get("study_id") != evidence["expected_study_id"]
            or selection_summary.get("dataset_state") != "complete"
            or selection_summary.get("successful_timing_units") != evidence["successful_timing_units"]
            or selection_summary.get("observed_admitted_periods") != evidence["observed_admitted_periods"]
            or evidence["successful_timing_units"] != 18
            or evidence["observed_admitted_periods"] != 108):
        raise PreparationError("Published prior 2048-row cohort is incomplete")
    qualifications = registration.get("qualifications")
    if not isinstance(qualifications, Mapping) or set(qualifications) != set(EXPECTED_QUALIFICATIONS):
        raise PreparationError("Registered plan lacks both source-pinned positive qualification bindings")
    required_qualification_fields = {"summary_path", "summary_sha256", "summary_publication_revision",
                                     "pin_path", "pin_sha256", "pin_publication_revision",
                                     "manifest_path", "manifest_sha256", "extension_sha256",
                                     "device_uuid", "driver"}
    for name, binding in qualifications.items():
        if not isinstance(binding, Mapping) or set(binding) != required_qualification_fields:
            raise PreparationError("Incomplete registered " + name + " summary/pin/build binding")
        for path_name in ("summary_path", "pin_path", "manifest_path"):
            _safe_relative(binding[path_name], name + " " + path_name)
        for hash_name in ("summary_sha256", "pin_sha256", "manifest_sha256", "extension_sha256"):
            _hex(binding[hash_name], _HEX64, name + " " + hash_name)
        for revision_name in ("summary_publication_revision", "pin_publication_revision"):
            _hex(binding[revision_name], _HEX40, name + " " + revision_name)
        if (not isinstance(binding["device_uuid"], str) or not binding["device_uuid"]
                or not isinstance(binding["driver"], str) or not binding["driver"]):
            raise PreparationError("Invalid registered " + name + " H100/driver identity")
    source_pin = registration.get("three_way_source_pin")
    if (not isinstance(source_pin, Mapping)
            or set(source_pin) != {"path", "sha256", "publication_revision"}):
        raise PreparationError("Three-way source pin and publication are not registered")
    _safe_relative(source_pin["path"], "three-way source pin")
    _hex(source_pin["sha256"], _HEX64, "three-way source pin sha256")
    _hex(source_pin["publication_revision"], _HEX40, "three-way source pin publication revision")
    for name in ("pilot_record_path", "timing_pin_path"):
        _safe_relative(registration.get(name), name)
    return registration


def prepare(plan, args, root=None):
    """Authenticate every published prerequisite and mint a process-local seal."""
    if not isinstance(plan, Mapping) or plan.get("registered") is not True:
        raise PreparationError("Unregistered prospective prototype: preparation is blocked")
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    registration = validate_registered_shape(plan, root)
    evidence = registration["selection_evidence"][0]
    require_source_pin_on_main(root, registration["three_way_source_pin"]["publication_revision"])
    plan_relative = "experiments/packing-three-way-2048-replication/design.json"
    plan_bytes = _read_root_file(root, plan_relative, "three-way plan")
    if json.loads(plan_bytes) != dict(plan):
        raise PreparationError("Loaded plan differs from the current literal design file")

    # Authenticate the preceding 18/144 cohort and its complete input closure.
    parent = registration["preceding_current_c"]
    parent_bytes = _read_root_file(root, parent["path"], "preceding current-C summary")
    published_parent = _published_file(root, parent["publication_revision"], parent["path"])
    parent_object = json.loads(parent_bytes)
    inventory = parent_object.get("inputs_sha256")
    if not isinstance(inventory, dict) or not inventory:
        raise PreparationError("Preceding current-C summary lacks its retained input inventory")
    # The parent summary inventories the exact historical inputs used for that
    # completed cohort. Later PRs may legitimately edit those paths, so batch
    # read the historical Git objects instead of comparing today's checkout.
    retained = published_blobs(root, parent["publication_revision"], inventory)
    parent_identity = validate_parent_summary_bytes(
        parent_bytes, parent["sha256"], published_parent, retained)

    # Authenticate both complete positive qualification packages, their ELF,
    # H100 identity, and every source file named by their original pins.
    extension_path = Path(args.extension)
    if not extension_path.is_absolute() or extension_path.is_symlink() or not extension_path.is_file():
        raise PreparationError("The reviewed remote C++ extension must be a regular absolute file")
    extension_bytes = extension_path.read_bytes()
    identities, manifests, qualification_maps = {}, {}, {}
    for kind, binding in registration["qualifications"].items():
        summary_bytes = _read_root_file(root, binding["summary_path"], kind + " summary")
        pin_bytes = _read_root_file(root, binding["pin_path"], kind + " source pin")
        manifest_bytes = _read_root_file(root, binding["manifest_path"], kind + " build manifest")
        published_summary = _published_file(root, binding["summary_publication_revision"], binding["summary_path"])
        published_pin = _published_file(root, binding["pin_publication_revision"], binding["pin_path"])
        if _published_file(root, binding["summary_publication_revision"], binding["manifest_path"]) != manifest_bytes:
            raise PreparationError(kind + " build manifest differs from its publication")
        pin = json.loads(pin_bytes)
        controller = pin.get("controller")
        if not isinstance(controller, dict) or not controller:
            raise PreparationError(kind + " qualification pin lacks its controller inventory")
        controller_bytes = {}
        for relative in controller:
            published = _git_blob(root, EXPECTED_QUALIFICATIONS[kind]["qualification_revision"], relative)
            controller_bytes[relative] = published
        manifest = json.loads(manifest_bytes)
        gpu = manifest.get("gpu", {})
        if (gpu.get("uuid") != binding["device_uuid"]
                or gpu.get("driver") != binding["driver"]):
            raise PreparationError(kind + " manifest identity differs from registered H100/driver")
        expected = dict(
            summary_sha256=binding["summary_sha256"], pin_sha256=binding["pin_sha256"],
            manifest_sha256=binding["manifest_sha256"], extension_sha256=binding["extension_sha256"],
            summary_publication_revision=binding["summary_publication_revision"],
            pin_publication_revision=binding["pin_publication_revision"],
            device_uuid=gpu.get("uuid"), driver=gpu.get("driver"))
        identities[kind] = validate_qualification_package(
            kind, expected, summary_bytes, pin_bytes, manifest_bytes, extension_bytes,
            published_summary, published_pin, controller_bytes)
        manifests[kind] = manifest
        qualification_maps[kind] = MappingProxyType(dict(controller))
    four_identity, two_identity = identities["four_physical"], identities["two_physical"]
    validate_qualification_pair(four_identity, two_identity)
    if sha(extension_bytes) != EXTENSION_SHA256:
        raise PreparationError("Runtime C++ extension bytes differ from both qualified build pins")

    # The new protocol itself must be tied to a source-published pin and the
    # exact normalized plan; only publication IDs and the pin digest are nulled
    # to avoid a self-referential Git commit hash.
    source_binding = registration["three_way_source_pin"]
    pin_bytes = _read_root_file(root, source_binding["path"], "three-way source pin")
    if sha(pin_bytes) != source_binding["sha256"]:
        raise PreparationError("Three-way source pin file hash differs from registered plan")
    published_pin = _published_file(root, source_binding["publication_revision"], source_binding["path"])
    published_plan = _git_blob(root, source_binding["publication_revision"], plan_relative)
    controls = {}
    for relative in CONTROL_NAMES:
        current = _read_root_file(root, relative, "three-way controller")
        if _git_blob(root, source_binding["publication_revision"], relative) != current:
            raise PreparationError("Three-way controller changed after its source pin: " + relative)
        controls[relative] = current
    source_identity = validate_three_way_source_pin(
        pin_bytes, published_pin, plan_bytes, published_plan, plan, controls)

    # Candidate revisions are separately pinned in each qualification summary;
    # the candidate and shared grouped helper are not entries in its controller map.
    expected_source_hashes = qualified_source_hashes(root)

    mode = getattr(args, "mode", None)
    if mode == "pilot":
        if getattr(args, "timing_pin", None) is not None:
            raise PreparationError("Fresh seed-9700 pilot must not load a timing pin")
        timing_bursts = None
        timing_pin_sha = None
    elif mode == "timing":
        relative = registration["timing_pin_path"]
        supplied = Path(getattr(args, "timing_pin", "")).resolve()
        expected_path = (root / relative).resolve()
        if supplied != expected_path or not supplied.is_file() or supplied.is_symlink():
            raise PreparationError("Timing must use the source-registered published TIMING_PIN path")
        timing_bytes = _read_root_file(root, relative, "three-way timing pin")
        timing_revision = _latest_publication_revision(root, relative, timing_bytes)
        timing = json.loads(timing_bytes)
        pilot_relative = registration["pilot_record_path"]
        pilot_bytes = _read_root_file(root, pilot_relative, "published three-way pilot record")
        pilot_revision = _latest_publication_revision(root, pilot_relative, pilot_bytes)
        pilot = json.loads(pilot_bytes)
        conditions = []
        if (pilot.get("study_id") != STUDY_ID or pilot.get("mode") != "pilot" or pilot.get("seed") != 9700
                or pilot.get("status") != "qualified" or pilot.get("gate_passed") is not True
                or pilot.get("supervisor_closed") is not True or pilot.get("plan_sha256") != sha(canonical(plan))
                or len(pilot.get("pilot_conditions", [])) != 9):
            raise PreparationError("Published pilot is not a closed positive nine-condition calibration")
        for row in pilot["pilot_conditions"]:
            samples = row.get("samples")
            if not isinstance(samples, list):
                raise PreparationError("Pilot condition lacks its five observed R8 samples")
            conditions.append(dict(backend=row.get("backend"), pool=row.get("pool"),
                                   cuda_seconds=[sample.get("cuda_event_seconds") for sample in samples],
                                   wall_seconds=[sample.get("wall_seconds") for sample in samples]))
        calibration = __import__("protocol").derive_pilot_work(conditions)
        required_timing = {"schema_version", "study_id", "plan_sha256", "source_pin_sha256",
                           "pilot_record_sha256", "pilot_publication_revision",
                           "timing_controller_sha256", "replay_bursts_per_period",
                           "projected_max_wall_seconds", "condition_medians"}
        if (not isinstance(timing, dict) or set(timing) != required_timing
                or timing.get("schema_version") != 1 or timing.get("study_id") != STUDY_ID
                or timing.get("plan_sha256") != sha(canonical(plan))
                or timing.get("source_pin_sha256") != source_identity["pin_sha256"]
                or timing.get("pilot_record_sha256") != sha(pilot_bytes)
                or timing.get("pilot_publication_revision") != pilot_revision
                or timing.get("timing_controller_sha256") != sha(_read_root_file(root, "analysis/packing-three-way-2048-replication/pin_timing.py", "timing pin controller"))
                or timing.get("replay_bursts_per_period") != calibration["burst_count"]
                or timing.get("projected_max_wall_seconds") != calibration["projected_max_wall_seconds"]
                or timing.get("condition_medians") != calibration["condition_medians"]):
            raise PreparationError("TIMING_PIN does not exactly match the published positive pilot")
        if _published_file(root, timing_revision, relative) != timing_bytes:
            raise PreparationError("TIMING_PIN publication bytes differ")
        if _published_file(root, pilot_revision, pilot_relative) != pilot_bytes:
            raise PreparationError("Pilot record publication bytes differ")
        timing_bursts = calibration["burst_count"]
        timing_pin_sha = sha(timing_bytes)
    else:
        raise PreparationError("Unknown or missing preparation mode")

    proof = dict(parent=dict(parent_identity),
                 selection_evidence=dict(path=evidence["path"], sha256=evidence["sha256"],
                                         publication_revision=evidence["publication_revision"]),
                 source=dict(source_identity),
                 qualifications={name: dict(value) for name, value in identities.items()},
                 extension_sha256=sha(extension_bytes))
    return PreparedThreeWay(
        plan_sha256=sha(canonical(plan)), parent_sha256=parent_identity["summary_sha256"],
        selection_sha256=evidence["sha256"],
        source_pin_sha256=source_identity["pin_sha256"],
        qualification_identity_sha256=MappingProxyType(identities),
        qualification_controller_hashes=MappingProxyType(qualification_maps),
        qualified_codegen=MappingProxyType({name: dict(value["codegen"])
                                             for name, value in identities.items()}),
        expected_source_hashes=MappingProxyType(expected_source_hashes),
        manifest=MappingProxyType(manifests["two_physical"]), extension_path=str(extension_path),
        timing_bursts=timing_bursts, timing_pin_sha256=timing_pin_sha,
        root_path=str(root), _seal=_SEAL)


def require_prepared(prepared, plan):
    if (type(prepared) is not PreparedThreeWay or prepared._seal is not _SEAL
            or prepared.plan_sha256 != sha(canonical(plan))):
        raise PreparationError("Only this process's source-verified preparation capability is accepted")
    return MappingProxyType({
        "study_id": STUDY_ID, "plan_sha256": prepared.plan_sha256,
        "parent_summary_sha256": prepared.parent_sha256,
        "selection_evidence_sha256": prepared.selection_sha256,
        "source_pin_sha256": prepared.source_pin_sha256,
        "qualification_identity_sha256": {
            name: dict(value) for name, value in prepared.qualification_identity_sha256.items()},
        "timing_pin_sha256": prepared.timing_pin_sha256,
        "timing_bursts": prepared.timing_bursts,
    })


@contextmanager
def _temporary_module_aliases(aliases):
    """Temporarily satisfy legacy short imports, restoring aliases on all exits."""
    previous = {name: sys.modules.get(name) for name in aliases}
    try:
        sys.modules.update(aliases)
        yield
    finally:
        for name, prior in previous.items():
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior


def _load_module(namespace, short_name, path):
    name = namespace + "_" + short_name
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PreparationError("Cannot load source-verified helper " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_qualification_helpers(prepared, plan):
    """Post-capability isolated helper interface; never loads candidate/native ops.

    This remains unreachable until a reviewed three-way source pin can mint a
    capability. Calls to `load_baseline` and `load_candidate` are deliberately
    left to a future guarded runtime.
    """
    require_prepared(prepared, plan)
    root = Path(prepared.root_path).resolve()
    loaded = {}
    for kind in EXPECTED_QUALIFICATIONS:
        source_map = prepared.qualification_controller_hashes[kind]
        directory_rel = "experiments/current-" + kind.replace("_", "-") + "-qualification/"
        required_modules = {directory_rel + name for name in
                            ("contract.py", "fixtures.py", "gpu_lock.py", "qualification.py")}
        if not required_modules.issubset(source_map):
            raise PreparationError("Source pin omits a qualification module needed for isolated import")
        for relative, expected in source_map.items():
            actual = sha(_read_root_file(root, relative, kind + " controller"))
            if actual != expected:
                raise PreparationError("Source-pinned " + kind + " helper changed: " + relative)
        directory = root / ("experiments/current-" + kind.replace("_", "-") + "-qualification")
        namespace = "_threeway_" + kind
        contract = _load_module(namespace, "contract", directory / "contract.py")
        fixtures = _load_module(namespace, "fixtures", directory / "fixtures.py")
        gpu_lock = _load_module(namespace, "gpu_lock", directory / "gpu_lock.py")
        aliases = {"contract": contract, "fixtures": fixtures, "gpu_lock": gpu_lock}
        try:
            with _temporary_module_aliases(aliases):
                qualification = _load_module(namespace, "qualification", directory / "qualification.py")
        except BaseException:
            for short_name in ("qualification", "gpu_lock", "fixtures", "contract"):
                sys.modules.pop(namespace + "_" + short_name, None)
            raise
        loaded[kind] = qualification
    return MappingProxyType(loaded)


def _git_blob(root, revision, relative):
    """Read a literal published blob; only reached after registration/source gates."""
    _hex(revision, _HEX40, "publication revision")
    _safe_relative(relative, "published blob")
    result = subprocess.run(["git", "-C", str(Path(root).resolve()), "cat-file", "blob",
                            revision + ":" + relative], check=True, capture_output=True, timeout=30)
    return result.stdout


def require_source_pin_on_main(root, revision):
    """Refuse local/remote execution until the registered pin is on origin/main."""
    _hex(revision, _HEX40, "three-way source-pin publication revision")
    result = subprocess.run(["git", "-C", str(Path(root).resolve()), "merge-base", "--is-ancestor",
                             revision, "origin/main"], capture_output=True, timeout=30)
    if result.returncode != 0:
        raise PreparationError("Registered source pin is not published on origin/main")
    return True


def published_blobs(root, revision, relatives):
    """Read many immutable Git blobs in one binary-safe cat-file invocation."""
    _hex(revision, _HEX40, "publication revision")
    names = list(relatives)
    if len(set(names)) != len(names):
        raise PreparationError("Published blob request contains duplicate paths")
    for relative in names:
        _safe_relative(relative, "published blob")
    if not names:
        return {}
    requests = b"".join((revision + ":" + name + "\n").encode("utf-8") for name in names)
    result = subprocess.run(["git", "-C", str(Path(root).resolve()), "cat-file", "--batch"],
                            input=requests, check=True, capture_output=True, timeout=120)
    raw, offset, output = result.stdout, 0, {}
    for name in names:
        newline = raw.find(b"\n", offset)
        if newline < 0:
            raise PreparationError("Published blob batch ended before its object header")
        header = raw[offset:newline].split()
        if len(header) != 3 or header[1] != b"blob" or not header[2].isdigit():
            raise PreparationError("A requested historical Git object is missing or is not a blob: " + name)
        size = int(header[2])
        begin, end = newline + 1, newline + 1 + size
        if end >= len(raw) or raw[end:end + 1] != b"\n":
            raise PreparationError("Published blob batch contains a truncated object")
        output[name] = raw[begin:end]
        offset = end + 1
    if offset != len(raw):
        raise PreparationError("Published blob batch contains unexpected trailing bytes")
    return output


def qualified_source_hashes(root):
    """Authenticate the original candidate/helper blobs at both fixed commits."""
    grouped = "experiments/rmsnorm-residual/vllm/grouped_kernel.py"
    candidates = {
        "four_physical": "experiments/current-four-physical-qualification/candidate_kernel.py",
        "two_physical": "experiments/current-two-physical-qualification/candidate_kernel.py",
    }
    retained = {}
    for kind, candidate in candidates.items():
        revision = EXPECTED_QUALIFICATIONS[kind]["candidate_revision"]
        blobs = published_blobs(root, revision, (grouped, candidate))
        for relative, raw in blobs.items():
            if _read_root_file(root, relative, "qualified original source") != raw:
                raise PreparationError("Original source differs from its fixed candidate Git revision: " + relative)
            if relative in retained and retained[relative] != raw:
                raise PreparationError("Four/two qualifications pin different shared grouped helper bytes")
            retained[relative] = raw
    return {relative: sha(raw) for relative, raw in retained.items()}


def _published_file(root, revision, relative):
    published = _git_blob(root, revision, relative)
    if _read_root_file(root, relative, "published " + relative) != published:
        raise PreparationError("Current file differs from its published Git object: " + relative)
    return published


def _latest_publication_revision(root, relative, expected_bytes):
    _safe_relative(relative, "published result")
    result = subprocess.run(["git", "-C", str(Path(root).resolve()), "log", "-1", "--format=%H", "--", relative],
                            check=True, capture_output=True, text=True, timeout=30)
    revision = result.stdout.strip()
    _hex(revision, _HEX40, "result publication revision")
    if _git_blob(root, revision, relative) != expected_bytes:
        raise PreparationError("Result differs from its latest Git publication: " + relative)
    return revision
