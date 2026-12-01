"""CPU-only design, source-gate, and record validation for context ownership.

This module deliberately imports no Torch, CUDA, NVML, or runtime component.
The diagnostic remains disabled until its separately published registration
and source pin are reviewed.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "plan.json"
STUDY_ID = "gpu-context-owner-qualification-nvml-20261201"
SOURCE_PIN_PATH = "results/gpu-context-ownership-nvml/SOURCE_PIN.json"
PARENT_ENERGY_REVISION = "42b2991df51a35d7875d441eeae981f3fcf8f1f2"
PARENT_ENERGY_PATH = "results/current-four-energy-p1/collected/timing/records/timing-p1-s7301.json"
PARENT_ENERGY_SHA256 = "3bf43503b5647a5d6b54c9d1e4309fa818453eda13b5ddea77cdceab97063d71"
PARENT_PILOT_REVISION = "92cae8f43d437d36b5084e0bd23d09b4cfba9bed"
PARENT_PILOT_PATH = "results/current-four-energy-p1/pilot-publication/pilot-s7300.json"
PARENT_PILOT_SHA256 = "3368b6d63d3b7e63750ec46498a7d623656fe10b01e8b04630f8f2c2b7040df1"
PARENT_ENERGY_COUNTER_PATH = "experiments/current-four-energy-p1/energy_counter.py"
PARENT_ENERGY_COUNTER_SHA256 = "98db5e5106e1728ee14200488a9f164631ae363925e929246e831be5333be788"
PARENT_CONTEXT_REVISION = "65e032a61ec1e8aa96cb91c85d152ce356854270"
PARENT_CONTEXT_PATH = "results/gpu-context-ownership/record.json"
PARENT_CONTEXT_SHA256 = "4ef7d811e313ae6a48e22eda31110670e9775361e7c46be1fb98370f92d2ea3c"

PARENT_V2_REVISION = "c01a7cc07ea83f80c861c549af2055478c8f0547"
PARENT_V2_PATH = "results/gpu-context-ownership-v2/record.json"
PARENT_V2_SHA256 = "dff9892b699e38a8793409e3fffa701268258cc9f36397e11ab7c3c2d40536ff"

GPU_UUID = "GPU-db5027cb-57e9-388b-012f-f4fb5cb28c2c"
GPU_DRIVER = "550.144.03"
RUNTIME_DRIVER_SHA256 = "ef2c53bf4addf72bccf67a9dffb75ef29b404269bd6b4f3b6f9d6b4b7a9fee39"
RUNTIME_DRIVER_SIZE = 28712096
ALLOCATIONS = (24 * (1 << 30), 48 * (1 << 30), 72 * (1 << 30))
MiB = 1 << 20
GiB = 1 << 30
_SEAL = object()

# These are the execution files controlled by the forthcoming source pin.
# Tests, report code, and documentation are deliberately auxiliary.
CONTROL_NAMES = tuple(
    "experiments/gpu-context-ownership-nvml/" + name
    for name in (
        "PLAN.md", "plan.json", "protocol.py", "runtime.py", "cuda_child.py",
        "nvml_observer.py", "cli.py", "gpu_lock.py", "nvml_process.py", "vendor/nvml.h", "abi_layout.json", "abi_probe.c",
    )
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def strict_json(data: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    def bad_constant(value):
        raise ValueError("Non-finite JSON constant: " + value)

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad_constant, parse_float=finite_float)


def _int(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _hex(value, size, label):
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{" + str(size) + r"}", value) is None:
        raise ValueError("Invalid " + label)
    return value


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class PreparedContextOwner:
    plan_sha256: str
    source_pin_sha256: str
    source_pin_path: str
    controller: dict
    public_proof: dict
    _seal: object = field(repr=False)


def load_plan() -> dict:
    plan = strict_json(PLAN_PATH.read_bytes())
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> dict:
    _require(isinstance(plan, dict), "Plan must be a JSON object")
    ctx = plan.get("contexts", {})
    sample = plan.get("sampling", {})
    registration = plan.get("registration", {})
    _require(
        plan.get("study_id") == STUDY_ID
        and type(plan.get("registered")) is bool
        and plan.get("maximum_unit_seconds") == 1200
        and plan.get("child_maximum_seconds") == 300
        and plan.get("cleanup_grace_seconds") == 30,
        "Study identity or bounded deadline changed",
    )
    _require(
        sample.get("maximum_resource_query_seconds") == 5,
        "Bounded native resource-query deadline changed",
    )
    _require(
        registration.get("source_pin_path") == SOURCE_PIN_PATH
        and registration.get("prior_energy_publication_revision") == PARENT_ENERGY_REVISION
        and registration.get("prior_energy_record_path") == PARENT_ENERGY_PATH
        and registration.get("prior_energy_record_sha256") == PARENT_ENERGY_SHA256
        and registration.get("prior_energy_terminal_status") == "energy_inconclusive"
        and registration.get("prior_energy_supervisor_returncode") == 3
        and registration.get("prior_energy_work_performed") is False
        and registration.get("prior_energy_inconclusive_reason") == "resource_process_before"
        and registration.get("prior_energy_observer_pid") == 3119167
        and registration.get("prior_energy_nvml_pid") == 3166878
        and registration.get("prior_pilot_publication_revision") == PARENT_PILOT_REVISION
        and registration.get("prior_pilot_record_path") == PARENT_PILOT_PATH
        and registration.get("prior_pilot_record_sha256") == PARENT_PILOT_SHA256
        and registration.get("prior_energy_counter_helper_sha256") == PARENT_ENERGY_COUNTER_SHA256
        and registration.get("required_gpu_uuid") == GPU_UUID
        and registration.get("required_gpu_driver") == GPU_DRIVER,
        "Immutable predecessor or target-device identity changed",
    )
    _require(registration.get("prior_context_publication_revision")==PARENT_CONTEXT_REVISION
             and registration.get("prior_context_record_path")==PARENT_CONTEXT_PATH
             and registration.get("prior_context_record_sha256")==PARENT_CONTEXT_SHA256,
             "Immutable strict-name diagnostic predecessor changed")
    _require(sample.get("process_name_policy")=="Process names unavailable in direct NVML APIs; record empty strings without host lookup."
             and sample.get("require_reported_type_c") is True, "Explicit empty-name policy changed")
    _require(registration.get("prior_v2_publication_revision")==PARENT_V2_REVISION
             and registration.get("prior_v2_record_path")==PARENT_V2_PATH
             and registration.get("prior_v2_record_sha256")==PARENT_V2_SHA256,
             "Immutable XML-timeout predecessor changed")
    _require(sample.get("process_capacity")==64 and sample.get("process_structure_size_bytes")==24
             and sample.get("process_header_sha256")=="5a9ed049520b02354b74280f3a1e83b27292cf9f7958beb227461c0bc8676b99"
             and sample.get("inventory_method")=="Direct documented v3 compute/graphics/MPS lists in one bounded NVML-only child per point",
             "Direct inventory method or ABI changed")
    _require(
        plan.get("environment") == {
            "python": "3.12.16",
            "pytorch": "2.14.0+cu126",
            "cuda_runtime": "12.6",
            "triton": "3.8.0",
            "gpu_name": "NVIDIA H100 80GB HBM3",
            "gpu_uuid": GPU_UUID,
            "driver": GPU_DRIVER,
            "observer_imports_torch": False,
        },
        "Pinned runtime environment changed",
    )
    _require(
        ctx.get("allocations_bytes") == list(ALLOCATIONS)
        and ctx.get("allocation_labels_gib") == [24, 48, 72]
        and ctx.get("dtype") == "uint8"
        and ctx.get("graph_kernel_nodes") == 64
        and ctx.get("graph_edges") == 63
        and ctx.get("graph_replays") == 64
        and ctx.get("full_buffer_fill_operations_per_context") == 4096
        and ctx.get("logical_bytes_written_per_context") == [x * 4096 for x in ALLOCATIONS]
        and "Triton 3.8.0" in ctx.get("fill_kernel", "")
        and "int64" in ctx.get("fill_kernel", "")
        and ctx.get("serial_context_order") == [24, 48, 72]
        and ctx.get("distinct_child_nonce_required") is True
        and ctx.get("distinct_nvml_pid_required") is True
        and ctx.get("child_maximum_seconds") == 300,
        "Context workload or allocation order changed",
    )
    _require(
        sample.get("initial_empty_samples") == 2
        and sample.get("per_context_before_empty_samples") == 2
        and sample.get("pre_samples_after_ready") == 3
        and sample.get("during_samples_minimum") == 3
        and sample.get("post_samples_before_child_exit") == 3
        and sample.get("after_empty_samples") == 2
        and sample.get("minimum_sample_spacing_ns") == 500_000_000
        and sample.get("empty_device_memory_tolerance_bytes") == GiB
        and sample.get("memory_restore_deadline_seconds") == 15
        and sample.get("process_memory_overhead_max_bytes") == 3 * GiB
        and sample.get("minimum_adjacent_process_memory_increase_bytes") == 20 * GiB
        and sample.get("required_process_type") == "C"
        and sample.get("compute_process_rows_during_context") == 1
        and sample.get("graphics_process_rows_allowed") == 0
        and sample.get("mps_process_rows_allowed") == 0
        and sample.get("all_rows_must_be_stable_within_context") is True
        and sample.get("all_process_rows_must_be_empty_between_contexts") is True
        and sample.get("minimum_free_bytes_before_first_allocation") == 72 * GiB + 4 * GiB + 64 * MiB + 8192,
        "Process sampling or resource bounds changed",
    )
    _require(
        plan.get("failure_policy") == {
            "ambiguous_pid_or_process_identity": "inconclusive_stop",
            "foreign_or_extra_gpu_process": "inconclusive_stop",
            "mps_or_graphics_process_present": "inconclusive_stop",
            "unavailable_or_invalid_process_inventory": "inconclusive_stop",
            "child_exit_or_nvml_timeout": "inconclusive_stop",
            "failed_context_cleanup": "inconclusive_stop",
            "automatic_retry": False,
            "continue_after_first_failed_context": False,
        },
        "Failure handling must remain fail-closed and non-retrying",
    )
    return plan


def require_registered(plan: dict) -> None:
    validate_plan(plan)
    if plan.get("registered") is not True:
        raise ValueError("Context owner diagnostic has registered=false; GPU path is disabled")
    reg = plan["registration"]
    if not re.fullmatch(r"https://github\.com/hyscodebase/h100-rmsnorm-lab/issues/[1-9][0-9]*", str(reg.get("issue_url"))):
        raise ValueError("A separately registered study issue is required")
    _hex(reg.get("prior_energy_publication_revision"), 40, "prior energy publication revision")
    _hex(reg.get("prior_pilot_publication_revision"), 40, "prior pilot publication revision")


def _git_blob(root: Path, revision: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), "cat-file", "blob", revision + ":" + path],
        check=True, capture_output=True, timeout=30,
    ).stdout


def _published_bytes(root: Path, revision: str, path: str, expected_sha: str) -> bytes:
    data = _git_blob(root, revision, path)
    local = (root / path).read_bytes()
    _require(data == local and sha(data) == expected_sha, "Published/local predecessor bytes differ: " + path)
    return data


def prepare(plan: dict, args, *, root: Path = ROOT) -> PreparedContextOwner:
    """Verify the false/registered source bundle and immutable predecessor bytes.

    `args.source_pin` is the locally materialized, separately reviewed source
    pin. This remains CPU-only and must run before runtime imports.
    """
    require_registered(plan)
    reg = plan["registration"]
    energy = strict_json(_published_bytes(root, reg["prior_energy_publication_revision"],
                                         reg["prior_energy_record_path"], reg["prior_energy_record_sha256"]))
    periods = energy.get("periods")
    period = periods[0] if isinstance(periods, list) and len(periods) == 1 else {}
    admission = period.get("resource_admission_before", {})
    _require(
        energy.get("study_id") == reg["prior_energy_study_id"]
        and energy.get("seed") == 7301
        and energy.get("status") == "energy_inconclusive"
        and energy.get("gate_passed") is False
        and energy.get("supervisor_closed") is True
        and energy.get("supervisor_returncode") == 3
        and energy.get("timing_admitted") is False
        and energy.get("energy_admitted") is False
        and energy.get("samples") == []
        and period.get("work_performed") is False
        and period.get("energy_admission", {}).get("reason") == "resource_process_before"
        and period.get("energy", {}).get("status") == "not_collected"
        and admission.get("eligible") is False
        and admission.get("status") == "external_compute_process_present"
        and admission.get("external_processes") == [{"pid": 3166878, "used_gpu_memory_mib": 74564}]
        and str(energy.get("inconclusive_reason", "")).startswith("Primary work was not enqueued: resource_process_before"),
        "The pinned first parent timing unit is not the expected closed no-primary-work inconclusive record",
    )
    pilot = strict_json(_published_bytes(root, reg["prior_pilot_publication_revision"],
                                        reg["prior_pilot_record_path"], reg["prior_pilot_record_sha256"]))
    _require(pilot.get("study_id") == reg["prior_energy_study_id"] and pilot.get("seed") == 7300
             and pilot.get("status") == "qualified" and pilot.get("gate_passed") is True,
             "The immutable parent pilot context differs")
    predecessor = strict_json(_published_bytes(root,PARENT_CONTEXT_REVISION,PARENT_CONTEXT_PATH,PARENT_CONTEXT_SHA256))
    _require(predecessor.get("status")=="inconclusive" and predecessor.get("supervisor_closed") is True
             and predecessor.get("supervisor_returncode")==3 and len(predecessor.get("contexts",[]))==1
             and not predecessor["contexts"][0].get("go_sent")
             and predecessor.get("inconclusive_reason")=="Inconclusive: NVML resource or XML process inventory unavailable",
             "Strict-name diagnostic failure differs")
    prior_v2 = strict_json(_published_bytes(root,PARENT_V2_REVISION,PARENT_V2_PATH,PARENT_V2_SHA256))
    _require(prior_v2.get("status")=="inconclusive" and prior_v2.get("supervisor_closed") is True
             and prior_v2.get("supervisor_returncode")==3 and len(prior_v2.get("contexts",[]))==1
             and prior_v2["contexts"][0].get("go_sent") is True and not prior_v2["contexts"][0].get("child_done"),
             "Interrupted XML-timeout predecessor differs")
    if Path(args.source_pin).resolve() != (root / reg["source_pin_path"]).resolve():
        raise ValueError("Source pin path differs from the registered path")
    pin_bytes = Path(args.source_pin).read_bytes()
    pin = strict_json(pin_bytes)
    _require(pin.get("schema_version") == 1 and pin.get("study_id") == STUDY_ID,
             "Source pin identity differs")
    plan_bytes = PLAN_PATH.read_bytes()
    _require(pin.get("plan_sha256") == sha(plan_bytes), "Source pin plan bytes differ")
    controller = pin.get("controller")
    _require(isinstance(controller, dict) and set(controller) == set(CONTROL_NAMES),
             "Source pin controller set differs")
    source_revision = _hex(pin.get("source_revision"), 40, "source pin source revision")
    for name in CONTROL_NAMES:
        raw = _published_bytes(root, source_revision, name, controller[name])
        _require(raw == (root / name).read_bytes(), "Source controller differs from local bytes: " + name)
    dependency_map = pin.get("dependencies")
    _require(dependency_map == {PARENT_ENERGY_COUNTER_PATH: PARENT_ENERGY_COUNTER_SHA256},
             "Pinned NVML helper dependency differs")
    _published_bytes(root, PARENT_ENERGY_REVISION, PARENT_ENERGY_COUNTER_PATH, PARENT_ENERGY_COUNTER_SHA256)
    plan_sha = sha(plan_bytes)
    public = {
        "plan_sha256": plan_sha,
        "source_pin_sha256": sha(pin_bytes),
        "source_revision": source_revision,
        "prior_v2_record_sha256": PARENT_V2_SHA256,
        "prior_context_record_sha256": PARENT_CONTEXT_SHA256,
        "prior_energy_record_sha256": reg["prior_energy_record_sha256"],
        "prior_pilot_record_sha256": reg["prior_pilot_record_sha256"],
        "required_gpu_uuid": GPU_UUID,
        "required_gpu_driver": GPU_DRIVER,
    }
    return PreparedContextOwner(plan_sha, sha(pin_bytes), str(args.source_pin), controller, public, _SEAL)


def require_prepared(prepared: PreparedContextOwner, plan: dict) -> dict:
    if (not isinstance(prepared, PreparedContextOwner) or prepared._seal is not _SEAL
            or prepared.plan_sha256 != sha(PLAN_PATH.read_bytes())
            or canonical(plan) != canonical(load_plan())):
        raise ValueError("Only this process's verified context-owner capability may enter runtime")
    return dict(prepared.public_proof)


def validate_child_source_gate(plan, source_pin, *, root=ROOT):
    """Recheck the published source in the new child before runtime imports."""
    from types import SimpleNamespace
    prepared = prepare(plan, SimpleNamespace(source_pin=source_pin), root=root)
    return require_prepared(prepared, plan)


def _check_sample(sample: dict, *, context: str) -> None:
    _require(isinstance(sample, dict) and sample.get("status") == "valid", context + ": invalid sample status")
    _require(_int(sample.get("perf_counter_ns"), minimum=1), context + ": missing sample time")
    _require(_int(sample.get("query_start_ns"), minimum=1)
             and _int(sample.get("query_end_ns"), minimum=sample["query_start_ns"]), context + ": invalid query interval")
    _require(sample.get("gpu_uuid") == GPU_UUID and sample.get("driver") == GPU_DRIVER,
             context + ": device identity differs")
    _require(isinstance(sample.get("resource"), dict)
             and _int(sample["resource"].get("memory_used_bytes")), context + ": missing device memory reading")
    from nvml_process import decode_inventory
    transport=sample.get('sampler_transport',{})
    _require(type(transport.get('returncode')) is int and transport['returncode']==0,
             context + ': missing native sampler closure')
    original=strict_json(transport.get('stdout',''))
    _require(original.get('status')=='valid' and original.get('native_inventory')==sample.get('native_inventory')
             and original.get('resource')==sample.get('resource') and original.get('processes')==sample.get('processes'),
             context + ': parsed process rows differ from original native buffers')
    _require(decode_inventory(sample.get("native_inventory"))==sample.get("processes"),
             context + ": parsed process rows differ from original native buffers")
    _require(all(sample['query_start_ns']<=call['start_ns']<=call['end_ns']<=sample['query_end_ns']
                 for call in sample['native_inventory']['calls']),context + ': native call outside query envelope')
    _require(isinstance(sample.get("processes"), list), context + ": missing process table")
    for row in sample["processes"]:
        _require(isinstance(row, dict) and _int(row.get("pid"), minimum=1)
                 and isinstance(row.get("type"), str) and isinstance(row.get("process_name"), str)
                 and _int(row.get("used_gpu_memory_bytes")), context + ": malformed process row")


def _sample_group(samples, *, context, expect_owner_pid=None, allocation=None, baseline_bytes=None,
                  empty=False, minimum_count=3, enforce_spacing=True):
    _require(isinstance(samples, list) and len(samples) >= minimum_count, context + ": too few point samples")
    for item in samples:
        _check_sample(item, context=context)
    times = [item["perf_counter_ns"] for item in samples]
    _require(all(b > a for a, b in zip(times, times[1:])), context + ": sample timestamps are not strictly increasing")
    if enforce_spacing:
        _require(all(b - a >= 500_000_000 for a, b in zip(times, times[1:])), context + ": sample spacing is too short")
    for item in samples:
        rows = item["processes"]
        if empty:
            _require(rows == [], context + ": expected empty process inventory")
            if baseline_bytes is not None:
                used = item["resource"]["memory_used_bytes"]
                _require(abs(used - baseline_bytes) <= GiB, context + ": device memory did not return near baseline")
        else:
            _require(len(rows) == 1, context + ": expected exactly one observed process row")
            row = rows[0]
            _require(row["type"] == "C" and "mps" not in row["process_name"].lower(),
                     context + ": process row is not a plain compute context")
            if expect_owner_pid is not None:
                _require(row["pid"] == expect_owner_pid, context + ": reported process ID changed")
            if allocation is not None:
                _require(allocation <= row["used_gpu_memory_bytes"] <= allocation + 3 * GiB,
                         context + ": per-process NVML memory falls outside the registered bounds")
    return samples


def _identity(value, *, label, nonce):
    _require(isinstance(value, dict) and _int(value.get("local_pid"), minimum=1)
             and value.get("nonce") == nonce
             and isinstance(value.get("nspid"), list) and value["nspid"]
             and all(_int(pid, minimum=1) for pid in value["nspid"])
             and value["nspid"][-1] == value["local_pid"]
             and _int(value.get("pid_namespace_inode"), minimum=1)
             and _int(value.get("proc_starttime_ticks"), minimum=1),
             label + ": malformed process identity")
    return value


def _empty_baseline(samples, *, label):
    _sample_group(samples, context=label, empty=True, minimum_count=2)
    values = [row["resource"]["memory_used_bytes"] for row in samples]
    _require(max(values) - min(values) <= GiB, label + ": baseline device memory is unstable")
    return values[-1]


def validate_completed_record(plan: dict, record: dict) -> dict:
    """Validate a closed single-unit record; retain failures as terminal data."""
    validate_plan(plan)
    _require(isinstance(record, dict) and record.get("schema_version") == 1
             and record.get("study_id") == STUDY_ID, "Record identity differs")
    _require(record.get("supervisor_closed") is True and _int(record.get("supervisor_returncode")),
             "Record is not supervisor-closed")
    cleanup = record.get("supervisor_cleanup")
    _require(isinstance(cleanup, dict) and cleanup.get("subreaper_enabled") is True
             and cleanup.get("group_empty") is True and cleanup.get("timed_out") is False
             and cleanup.get("descendants_present_after_observer_exit") is False
             and isinstance(cleanup.get("adopted_children_reaped"), list),
             "Supervisor did not prove complete child cleanup")
    status = record.get("status")
    contexts = record.get("contexts")
    _require(isinstance(contexts, list) and len(contexts) <= 3, "Malformed partial context list")
    if status == "inconclusive":
        _require(record.get("gate_passed") is False and isinstance(record.get("inconclusive_reason"), str)
                 and bool(record["inconclusive_reason"].strip())
                 and record["supervisor_returncode"] == 3,
                 "Inconclusive record must be closed with code 3 and a reason")
        return {"status": status, "contexts_observed": len(contexts), "qualified": False}
    if status == "runtime_rejection":
        _require(record.get("gate_passed") is False and record["supervisor_returncode"] == 1
                 and isinstance(record.get("failure_reason"), str) and record["failure_reason"].strip(),
                 "Runtime rejection record is malformed")
        return {"status": status, "contexts_observed": len(contexts), "qualified": False}
    _require(status == "qualified" and record.get("gate_passed") is True
             and record["supervisor_returncode"] == 0, "Unknown or inconsistent terminal status")
    proof = record.get("public_proof")
    _require(isinstance(proof, dict) and proof.get("plan_sha256") == sha(PLAN_PATH.read_bytes())
             and _hex(proof.get("source_pin_sha256"), 64, "public source pin digest"),
             "Prepared public proof is missing or differs from the frozen plan")
    _require(record.get("gpu_uuid") == GPU_UUID and record.get("driver") == GPU_DRIVER,
             "Top-level device identity differs")
    _require(_int(record.get("observer_pid"), minimum=1), "Observer PID is missing")
    baseline = record.get("baseline_device_memory_used_bytes")
    _require(_int(baseline), "Initial device memory baseline is missing")
    before = _empty_baseline(record.get("before_empty_samples"), label="initial empty baseline")
    _require(abs(before - baseline) <= GiB, "Initial empty baseline differs from declared baseline")
    _require(len(contexts) == 3, "A passing diagnostic requires exactly three contexts")
    seen_nonces, seen_child_pids, seen_owner_pids, last_memory = set(), set(), set(), None
    _require(record.get("observer_runtime_imports") == {"torch": False, "triton": False},
             "Observer imported a GPU runtime")
    for index, (context, allocation) in enumerate(zip(contexts, ALLOCATIONS)):
        label = "context " + str(index + 1)
        _require(isinstance(context, dict) and context.get("index") == index
                 and context.get("allocation_bytes") == allocation, label + ": allocation/order differs")
        nonce = context.get("nonce")
        _require(isinstance(nonce, str) and nonce and nonce not in seen_nonces, label + ": nonce missing or reused")
        seen_nonces.add(nonce)
        prior_baseline = _empty_baseline(context.get("before_empty_samples"), label=label + " pre-child empty")
        _require(abs(prior_baseline - baseline) <= GiB, label + ": inter-context memory differs from baseline")
        launch = _identity(context.get("launch_identity"), label=label + " launch", nonce=nonce)
        ready = _identity(context.get("ready"), label=label + " ready", nonce=nonce)
        for key in ("local_pid", "nspid", "pid_namespace_inode", "proc_starttime_ticks"):
            _require(launch.get(key) == ready.get(key), label + ": child identity changed between launch and ready")
        _require(context.get("spawn_pid") == ready["local_pid"]
                 and ready["local_pid"] not in seen_child_pids
                 and ready.get("gpu_uuid") == GPU_UUID and ready.get("driver") == GPU_DRIVER,
                 label + ": unique child or device identity differs")
        seen_child_pids.add(ready["local_pid"])
        validate_ready_evidence(ready, allocation)
        pre = _sample_group(context.get("pre_samples"), context=label + " ready pre-work",
                            allocation=allocation, minimum_count=3)
        during = _sample_group(context.get("during_samples"), context=label + " during work",
                               allocation=allocation, minimum_count=3)
        post = _sample_group(context.get("post_samples"), context=label + " post-work",
                             allocation=allocation, minimum_count=3)
        owner_rows = [row for group in (pre, during, post) for row in (item["processes"][0] for item in group)]
        owner_pid = owner_rows[0]["pid"]
        process_name = owner_rows[0]["process_name"]
        _require(owner_pid not in seen_owner_pids, label + ": NVML owner PID reused across children")
        seen_owner_pids.add(owner_pid)
        _require(all(row["pid"] == owner_pid and row["process_name"] == process_name for row in owner_rows),
                 label + ": singleton process row changed across stages")
        owner_memory = [row["used_gpu_memory_bytes"] for row in owner_rows]
        _require(max(owner_memory) - min(owner_memory) <= GiB,
                 label + ": per-process NVML memory is unstable")
        mem = sorted(owner_memory)[len(owner_memory) // 2]
        if last_memory is not None:
            _require(mem - last_memory >= 20 * GiB, label + ": allocation step did not produce the required NVML memory increase")
        last_memory = mem
        work = context.get("child_done")
        _require(isinstance(work, dict) and work.get("nonce") == nonce
                 and work.get("local_pid") == ready["local_pid"]
                 and work.get("graph_node_count") == 64
                 and work.get("graph_replays") == 64
                 and work.get("fill_nodes") == 4096
                 and work.get("allocation_bytes") == allocation
                 and work.get("logical_bytes_written") == allocation * 4096
                 and work.get("device_sync") is True and work.get("canary_valid") is True,
                 label + ": known CUDA work evidence differs")
        start, end = work.get("work_start_ns"), work.get("work_end_ns")
        _require(_int(start, minimum=1) and _int(end, minimum=start) and (end - start) <= 300_000_000_000,
                 label + ": invalid or overlong child work interval")
        for item in during:
            _require(start <= item["query_start_ns"] <= item["query_end_ns"] <= end,
                     label + ": during-work resource observation falls outside GPU work")
        validate_canary(work.get("canary"), allocation, ready["fill_launch"]["grid"], nonce)
        exit_info = context.get("exit")
        _require(isinstance(exit_info, dict) and exit_info.get("waited") is True
                 and exit_info.get("returncode") == 0 and _int(exit_info.get("finished_ns"), minimum=end)
                 and exit_info["finished_ns"] - end <= 15_000_000_000,
                 label + ": child was not cleanly reaped within the deadline")
        _require(context.get("release_sent") is True, label + ": missing release handshake")
        empty_after = _sample_group(context.get("after_empty_samples"), context=label + " post-exit empty",
                                    empty=True, baseline_bytes=baseline, minimum_count=2)
        _require(empty_after[-1]["perf_counter_ns"] - exit_info["finished_ns"] <= 15_000_000_000,
                 label + ": empty inventory was not observed within 15 seconds")
        _require(context.get("memory_restored") is True, label + ": device memory was not restored")
    return {"status": "qualified", "contexts_observed": 3, "qualified": True,
            "behavioral_owner_pids": sorted(seen_owner_pids), "allocations_bytes": list(ALLOCATIONS)}


def validate_canary(canary, allocation, grid, nonce):
    from cuda_child import canary_indices
    _require(isinstance(canary, dict) and canary.get("indices") == canary_indices(allocation, grid)
             and canary.get("expected") == int(nonce[:2], 16)
             and canary.get("observed") == [int(nonce[:2], 16)] * len(canary["indices"])
             and canary.get("valid") is True, "Selected 64-bit address canary differs")


def validate_ready_evidence(ready, allocation):
    from cuda_child import validate_graph
    _require(ready.get("environment") == dict(torch="2.14.0+cu126", torch_cuda="12.6",
        triton="3.8.0", python="3.12.16", compute_capability=[9, 0], device_count=1),
        "Actual child runtime environment differs")
    _require(ready.get("memory", {}).get("allocation_bytes") == allocation
             and ready["memory"].get("free_bytes", 0) >= 4 * GiB, "Child allocation/headroom differs")
    launch = ready.get("fill_launch", {})
    _require(_int(launch.get("actual_sm_count"), minimum=1)
             and launch.get("grid") == 8 * launch["actual_sm_count"]
             and launch.get("block_elements") == 65536 and launch.get("num_warps") == 8
             and launch.get("index_dtype") == "int64" and launch.get("persistent_grid_stride") is True,
             "Fill launch or address width differs")
    graph = ready.get("graph", {})
    rebuilt = validate_graph(graph.get("nodes", []), graph.get("node_types", []), graph.get("edges", []))
    _require(all(graph.get(key) == rebuilt[key] for key in rebuilt)
             and len(graph.get("api_calls", [])) == 68
             and all(type(row.get("status")) is int and row["status"] == 0 for row in graph["api_calls"]),
             "Retained actual graph/API evidence differs")
    maps = ready.get("native_library_maps", [])
    drivers = [row for row in maps if Path(row.get("mapped_path", "")).name.startswith("libcuda.so")]
    _require(len(drivers) == 1 and drivers[0].get("pathname_matches_maps_identity") is True
             and drivers[0].get("pathname_file_sha256") == RUNTIME_DRIVER_SHA256
             and drivers[0].get("size_bytes") == RUNTIME_DRIVER_SIZE
             and not any("/stubs/" in row.get("mapped_path", "") for row in maps),
             "Actual mapped CUDA driver is unavailable, changed or a stub")
    codegen = ready.get("fill_codegen", {})
    _require(codegen.get("num_warps") == 8 and _int(codegen.get("n_regs"))
             and _int(codegen.get("n_spills")), "Fill codegen resources missing")
    artifacts = codegen.get("artifacts", {})
    _require({"ptx", "cubin"}.issubset(artifacts), "Compiled fill artifacts missing")
    import base64
    for kind, item in artifacts.items():
        _require(kind in ("ptx", "cubin", "ttgir"), "Unknown compiled artifact kind")
        data = base64.b64decode(item["base64"], validate=True)
        _require(0 < len(data) <= 16 * (1 << 20) and len(data) == item.get("size_bytes")
                 and sha(data) == item.get("sha256"), "Compiled artifact bytes differ")
    initialization = ready.get("initialization", {})
    _require(initialization.get("fill_launches") == 1 and initialization.get("logical_bytes_written") == allocation
             and initialization.get("device_sync") is True, "Initialization work differs")
    validate_canary(initialization.get("canary"), allocation, launch["grid"], ready["nonce"])
