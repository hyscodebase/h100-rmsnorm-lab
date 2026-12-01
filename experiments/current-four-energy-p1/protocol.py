"""CPU-only registration, eligibility and prepared-capability gates.

No Torch, CUDA, SSH, driver, or GPU imports occur here. A runtime capability
requires the registered plan and all literal source/build/predecessor pins.
"""

from dataclasses import dataclass, field
import csv
import hashlib
import importlib.util
import json
import io
import math
from pathlib import Path
import re
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "plan.json"
STUDY_ID = "current-four-energy-p1-20261201"
CONTROL_NAMES = tuple("experiments/current-four-energy-p1/" + name for name in
                      ("PLAN.md", "plan.json", "protocol.py", "energy_counter.py", "reset_kernel.py",
                       "graph_metadata.py", "runtime.py", "cli.py", "gpu_lock.py", "campaign.py"))
_SEAL = object()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hex(value, size, label):
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{" + str(size) + r"}", value) is None:
        raise ValueError("Invalid " + label)
    return value


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _normalize_seed_ratio_map(value):
    """JSON object keys are strings; normalize only canonical decimal seed keys."""
    if not isinstance(value, dict):
        raise ValueError("Registered prior P1 gate must be a seed-to-ratios map")
    normalized = {}
    try:
        for key, ratios in value.items():
            seed = int(key)
            if str(seed) != str(key) or seed in normalized:
                raise ValueError
            normalized[seed] = ratios
    except (TypeError, ValueError):
        raise ValueError("Registered prior P1 gate seed keys are invalid") from None
    return normalized


@dataclass(frozen=True)
class PreparedPipeline:
    plan_sha256: str
    eligibility_sha256: str
    pipeline_pin_sha256: str
    ablation_pin_sha256: str
    manifest_sha256: str
    extension_sha256: str
    prior_pipeline_summary_sha256: str
    source_identity: dict
    manifest: dict
    prior_controller: dict
    timing_pin_sha256: str | None
    _seal: object = field(repr=False)


def load_plan() -> dict:
    plan = json.loads(PLAN_PATH.read_bytes())
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> dict:
    expected_order = {str(seed): {"pool_order": [1], "backend_order": ("ABBA" if index % 2 == 0 else "BAAB")}
                      for index, seed in enumerate(range(7301, 7307))}
    if (plan.get("study_id") != STUDY_ID or type(plan.get("registered")) is not bool
            or plan.get("maximum_unit_seconds") != 900 or plan.get("cleanup_grace_seconds") != 30
            or plan.get("operator", {}).get("upstream_revision") != "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
            or plan.get("operator", {}).get("candidate_revision") != "9766027186dec9e42a2f64c794ea8855e804e74e"
            or plan.get("operator", {}).get("candidate_kernel_sha256") != "8584ce788b35a6478810bf14ada97aee6ca5f0357359b99df5782c82609080ab"
            or plan.get("operator", {}).get("candidate_helpers_revision") != "86988d5a23eba930d29f92610b1b46c10fff9508"
            or plan.get("operator", {}).get("extension_sha256") != "86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a"
            or plan.get("tensor", {}).get("dtype") != "bfloat16"
            or plan.get("tensor", {}).get("rows") != 2048
            or plan.get("tensor", {}).get("width") != 4096
            or plan.get("tensor", {}).get("epsilon") != 1e-6
            or plan.get("tensor", {}).get("pool_sizes") != [1]
            or plan.get("tensor", {}).get("graph_pairs") != 1152
            or plan.get("tensor", {}).get("streams", plan.get("tensor", {}).get("stream_count")) != 1
            or plan.get("tensor", {}).get("pairs_per_graph_node_count", plan.get("tensor", {}).get("graph_kernel_nodes")) != 2304
            or plan.get("tensor", {}).get("source_input_residual_bytes") != 33554432
            or plan.get("tensor", {}).get("weight_bytes") != 8192
            or plan.get("tensor", {}).get("total_pool_bytes_both_implementations") != 72 * (1 << 30)
            or plan.get("tensor", {}).get("logical_output_pool_bytes_both_backends") != 72 * (1 << 30)
            or plan.get("qualification", {}).get("compare") != ["updated_residual", "normalized_output"]
            or plan.get("qualification", {}).get("bit_mismatches_required") != 0
            or plan.get("qualification", {}).get("active_pool_validation") != "chunked comparisons bounded to 64 MiB temporary; check every slot for both implementations"
            or plan.get("qualification", {}).get("verify_source_hashes_pointers_before_and_after_each_period") is not True
            or plan.get("qualification", {}).get("pre_allocation_minimum_free_bytes") != 81671495680
            or plan.get("qualification", {}).get("post_capture_minimum_free_bytes") != 4294967296
            or plan.get("pilot", {}).get("seed") != 7300
            or plan.get("pilot", {}).get("pool") != 1
            or plan.get("pilot", {}).get("replays_per_burst") != 8
            or plan.get("pilot", {}).get("samples_per_backend") != 5
            or plan.get("timing", {}).get("heldout_seeds") != [7301, 7302, 7303, 7304, 7305, 7306]
            or plan.get("timing", {}).get("pool") != 1
            or plan.get("timing", {}).get("units") != 6
            or plan.get("timing", {}).get("periods_per_unit") != 4
            or plan.get("timing", {}).get("order_balance") != expected_order
            or plan.get("timing", {}).get("total_periods") != 24
            or plan.get("timing", {}).get("cuda_end_event_blocking") is not True
            or plan.get("timing", {}).get("same_replay_work_all_conditions") is not True
            or plan.get("timing", {}).get("replays_per_burst") != 8
            or plan.get("timing", {}).get("wall_and_cuda_event_throughput") is not True
            or plan.get("timing", {}).get("cpu_scope") != "calling-thread loop including inter-burst bookkeeping"
            or plan.get("timing", {}).get("performance_collection") is not True
            or plan.get("timing", {}).get("fixed_burst_count_from_timing_pin") is not True
            or plan.get("telemetry", {}).get("pre_allocation_minimum_free_bytes") != 72 * (1 << 30) + 4 * (1 << 30) + 64 * (1 << 20) + 8192
            or plan.get("telemetry", {}).get("post_capture_minimum_free_bytes") != 4 * (1 << 30)
            or plan.get("telemetry", {}).get("auto_shrink_pool_on_resource_failure") is not False):
        raise ValueError("P1 energy plan differs from the frozen workload, energy gates, or ABBA/BAAB order")
    registration = plan.get("registration")
    if not isinstance(registration, dict):
        raise ValueError("Explicit registration and eligibility metadata are required")
    if registration.get("prior_ablation_candidate_sha256") != plan["operator"]["candidate_kernel_sha256"]:
        raise ValueError("Registered candidate source hash differs from the declared candidate bytes")
    known = {
        "prior_ablation_qualification_revision":"25474ebdbd01a0231c170d86dc3f38d459a7d8dc",
        "prior_ablation_source_pin_sha256":"ee701ff6d50bebc16af07a46027e72c11c4f8f4f6a9ae5b429dbf957a7e3cdd3",
        "prior_ablation_manifest_sha256":"eddb89e54b61fe50b704a43f93498f8b21ce471c0bd2a58487cba5d7136fa69b",
        "prior_ablation_controller_sha256":"808f446a0679cb814a7342a96b75b14396c8fe582c768d2047911ae5ccad849f",
        "prior_qualification_source_identity_sha256":"3131195968629d657a5f62a85492a63e2d542a8334e2f525e05d4857dc7b5067",
        "prior_ablation_candidate_revision":"9766027186dec9e42a2f64c794ea8855e804e74e",
        "prior_ablation_extension_sha256":"86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a",
    }
    if any(registration.get(name) != value for name,value in known.items()):
        raise ValueError("Four-physical qualification source/build identity differs from its fixed predecessor")
    codegen = registration.get("qualified_candidate_codegen", {})
    if (registration.get("candidate_kernel_sha256") != plan["operator"]["candidate_kernel_sha256"]
            or registration.get("candidate_revision") != plan["operator"]["candidate_revision"]
            or registration.get("prior_pipeline_current_c_extension_sha256") != plan["operator"]["extension_sha256"]
            or registration.get("candidate_num_warps") != codegen.get("num_warps")
            or registration.get("candidate_registers") != codegen.get("n_regs")
            or registration.get("candidate_spills") != codegen.get("n_spills")
            or registration.get("candidate_ptx_sha256") != codegen.get("artifact_sha256", {}).get("ptx")
            or registration.get("candidate_cubin_sha256") != codegen.get("artifact_sha256", {}).get("cubin")
            or registration.get("reset_num_warps") != 8):
        raise ValueError("Energy-study candidate/reset identity differs from the qualified four-warp build")
    semantics = plan.get("counter_semantics", {})
    if (semantics.get("field_id") != 83 or semantics.get("value_unit") != "millijoules"
            or semantics.get("timestamp_unit") != "CPU epoch microseconds"
            or semantics.get("timestamp_resolution_bin_ns") != 1000
            or semantics.get("latency_usec_is_nvml_field_update_time") is not True
            or semantics.get("api_call_start_end_recorded_separately") is not True
            or semantics.get("accuracy_bound") is not None
            or semantics.get("physical_integration_interval") is not None
            or semantics.get("boundary_interval_is_measurement_accuracy") is not False):
        raise ValueError("NVML field-83 semantic claims differ from the bounded protocol")
    return plan


def require_registered(plan: dict) -> None:
    validate_plan(plan)
    if plan.get("registered") is not True:
        raise ValueError("Draft C-buffer pipeline has registered=false; runtime path is disabled")
    reg = plan["registration"]
    if not re.fullmatch(r"https://github\.com/hyscodebase/h100-rmsnorm-lab/issues/[1-9][0-9]*", str(reg.get("issue_url"))):
        raise ValueError("A separately registered pipeline issue is required")
    required = (
        "prior_ablation_publication_revision", "prior_ablation_summary_path", "prior_ablation_summary_sha256",
        "prior_ablation_qualification_revision",
        "prior_ablation_review_url", "prior_ablation_source_pin_sha256", "prior_ablation_manifest_sha256",
        "prior_ablation_controller_sha256", "prior_ablation_candidate_revision", "prior_ablation_candidate_sha256",
        "prior_ablation_extension_sha256", "matched_predecessor_all_matched", "matched_predecessor_sha256",
        "matched_predecessor_path", "required_gpu_uuid", "required_gpu_driver",
        "prior_qualification_source_identity_sha256", "prior_qualification_report_path",
        "prior_qualification_report_sha256", "qualified_candidate_codegen",
        "prior_pipeline_publication_revision", "prior_pipeline_data_revision", "prior_pipeline_summary_path", "prior_pipeline_summary_sha256",
        "prior_pipeline_primary_path", "prior_pipeline_primary_sha256", "prior_pipeline_report_path",
        "prior_pipeline_report_sha256", "prior_pipeline_final_review_path", "prior_pipeline_final_review_sha256",
        "prior_pipeline_review_url", "prior_pipeline_controller_sha256", "prior_pipeline_pin_sha256",
        "prior_pipeline_timing_pin_sha256", "prior_pipeline_source_summary_sha256",
        "prior_pipeline_reporter_path", "prior_pipeline_reporter_sha256", "prior_pipeline_controller_revision",
        "prior_pipeline_current_c_extension_sha256",
    )
    if any(reg.get(name) is None for name in required):
        raise ValueError("Published, reviewed eligibility metadata is incomplete")
    for name in ("prior_ablation_publication_revision", "prior_ablation_qualification_revision",
                 "prior_ablation_candidate_revision", "prior_pipeline_publication_revision"):
        _hex(reg[name], 40, name)
    for name in ("prior_ablation_summary_sha256", "prior_ablation_source_pin_sha256",
                 "prior_ablation_manifest_sha256", "prior_ablation_controller_sha256",
                 "prior_ablation_candidate_sha256", "prior_ablation_extension_sha256",
                 "matched_predecessor_sha256", "prior_qualification_source_identity_sha256",
                 "prior_qualification_report_sha256", "prior_pipeline_summary_sha256",
                 "prior_pipeline_primary_sha256", "prior_pipeline_report_sha256",
                 "prior_pipeline_final_review_sha256", "prior_pipeline_controller_sha256",
                 "prior_pipeline_pin_sha256", "prior_pipeline_timing_pin_sha256",
                 "prior_pipeline_source_summary_sha256", "prior_pipeline_reporter_sha256"):
        _hex(reg[name], 64, name)
    if reg["matched_predecessor_all_matched"] is not True:
        raise ValueError("Reviewed predecessor audit must report all_matched=true")
    for name in ("prior_ablation_review_url",):
        if not str(reg[name]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/"):
            raise ValueError("A reviewed ablation result link is required")
    if not str(reg["prior_pipeline_review_url"]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/"):
        raise ValueError("A reviewed full-pipeline result link is required")
    for name in ("prior_ablation_summary_path", "matched_predecessor_path"):
        path = Path(reg[name])
        if path.is_absolute() or ".." in path.parts or not str(path).startswith("results/"):
            raise ValueError("Eligibility evidence path must be a safe repository results path")
    if (reg["prior_qualification_report_path"] != "experiments/current-four-physical-qualification/report.py"
            or reg["prior_pipeline_reporter_path"] != "experiments/four-physical-c-buffer-pipeline/report.py"):
        raise ValueError("The reviewed four-physical qualification reporter is required")
    validate_codegen_identity(reg["qualified_candidate_codegen"])


def validate_codegen_identity(identity):
    if (not isinstance(identity, dict) or set(identity) != {"num_warps", "n_regs", "n_spills", "artifact_sha256"}
            or type(identity.get("num_warps")) is not int or identity["num_warps"] != 4
            or any(type(identity.get(n)) is not int or identity[n] < 0 for n in ("n_regs", "n_spills"))
            or not isinstance(identity.get("artifact_sha256"), dict)
            or set(identity["artifact_sha256"]) != {"ptx", "cubin"}):
        raise ValueError("An actual qualified four-warp PTX/cubin/resource identity is required")
    for name,digest in identity["artifact_sha256"].items():
        _hex(digest,64,"qualified candidate "+name)
    return identity


def derive_pilot_work(conditions):
    """Protocol copy of runtime calibration, kept dependency-free for offline admission."""
    if not isinstance(conditions, list) or len(conditions) != 2:
        raise ValueError("Pilot requires the two unique backend/P1 conditions")
    projections = []
    seen = set()
    for condition in conditions:
        key = condition.get("backend"), condition.get("pool")
        if key in seen or key not in (("A", 1), ("B", 1)):
            raise ValueError("Pilot condition grid differs from P1 A/B")
        seen.add(key)
        samples = condition.get("samples")
        if not isinstance(samples, list) or len(samples) != 5:
            raise ValueError("Pilot requires five samples per P1 condition")
        for sample in samples:
            if (sample.get("replay_count") != 8
                    or not _finite_number(sample.get("wall_seconds")) or sample["wall_seconds"] <= 0
                    or not _finite_number(sample.get("cuda_event_seconds")) or sample["cuda_event_seconds"] <= 0):
                raise ValueError("Pilot sample must be a finite positive R8 burst")
        projections.append(dict(backend=key[0], pool=key[1],
            median_cuda_event_seconds=statistics.median(s["cuda_event_seconds"] for s in samples),
            median_wall_seconds=statistics.median(s["wall_seconds"] for s in samples)))
    if seen != {("A", 1), ("B", 1)}:
        raise ValueError("Pilot condition grid is incomplete")
    bursts = math.ceil(30.0 / min(item["median_cuda_event_seconds"] for item in projections))
    for item in projections:
        item["projected_cuda_event_seconds"] = bursts * item["median_cuda_event_seconds"]
        item["projected_wall_seconds"] = bursts * item["median_wall_seconds"]
    fastest = min(item["projected_cuda_event_seconds"] for item in projections)
    slowest = max(item["projected_wall_seconds"] for item in projections)
    result = dict(replay_bursts_per_period=bursts, fastest_projected_cuda_event_seconds=fastest,
                  slowest_projected_wall_seconds=slowest, condition_projections=projections)
    if fastest < 30 or slowest > 90:
        raise ValueError("Pilot common work rule must target >=30 event seconds and project <=90 wall seconds")
    return result


def validate_positive_ablation_summary(summary: dict, registration: dict) -> None:
    """Require the closed positive exact-output grid, without importing runtimes."""
    source = summary.get("source", {})
    counts = summary.get("counts", {})
    repeated = summary.get("repeated_pass_agreement", {})
    expected_counts = {
        "first_pass_fixture_comparisons": 128,
        "matched_recheck_comparisons": 128,
        "paired_comparisons_including_rechecks": 256,
        "baseline_operator_invocations": 256,
        "candidate_operator_invocations": 256,
        "combined_norm_operator_invocations": 512,
    }
    if (summary.get("schema_version") != 1
            or summary.get("study_id") != "current-vllm-four-physical-qualification-20261201"
            or summary.get("dataset_state") != "complete"
            or summary.get("registered") is not True
            or type(summary.get("registered_units")) is not int or summary["registered_units"] != 16
            or type(summary.get("observed_units")) is not int or summary["observed_units"] != 16
            or summary.get("qualification_passed") is not True
            or summary.get("eligible_for_separate_future_performance_review") is not True
            or summary.get("unit_outcomes") != {"qualified": 16}
            or summary.get("performance_collection") is not False
            or any(type(counts.get(name)) is not int or counts[name] != value for name, value in expected_counts.items())
            or source.get("qualification_revision") != registration["prior_ablation_qualification_revision"]
            or source.get("candidate_revision") != registration["prior_ablation_candidate_revision"]
            or source.get("manifest_sha256") != registration["prior_ablation_manifest_sha256"]
            or source.get("extension_sha256") != registration["prior_ablation_extension_sha256"]
            or source.get("source_identity_sha256") != registration["prior_qualification_source_identity_sha256"]
            or source.get("pin_sha256") != registration["prior_ablation_source_pin_sha256"]
            or source.get("reporter_sha256") != registration["prior_qualification_report_sha256"]
            or repeated.get("all_pairs_identical") is not True or repeated.get("paired_cases") != 128):
        raise ValueError("Prior four-physical qualification summary is not the complete registered positive closure")
    if (source.get("candidate_revision") != "9766027186dec9e42a2f64c794ea8855e804e74e"
            or source.get("upstream_revision") != "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"):
        raise ValueError("Positive qualification was not for the pinned current-C/candidate pair")
    expected_units = {(rows, seed) for rows in (256, 512, 1024, 2048) for seed in (6500, 6501, 6900, 6901)}
    units, observed = summary.get("units"), set()
    if not isinstance(units, list) or len(units) != 16:
        raise ValueError("Prior positive qualification unit matrix is incomplete")
    for unit in units:
        key = (unit.get("rows"), unit.get("seed"))
        if (type(unit.get("rows")) is not int or type(unit.get("seed")) is not int
                or key not in expected_units or key in observed or unit.get("status") != "qualified"
                or unit.get("gate_passed") is not True or unit.get("supervisor_closed") is not True
                or type(unit.get("supervisor_returncode")) is not int or unit["supervisor_returncode"] != 0
                or unit.get("passed_fixtures") != 8
                or unit.get("normalized_output_bit_mismatches") != 0
                or unit.get("updated_residual_bit_mismatches") != 0
                or type(unit.get("baseline_call_count")) is not int or unit["baseline_call_count"] != 16
                or type(unit.get("candidate_call_count")) is not int or unit["candidate_call_count"] != 16):
            raise ValueError("Prior four-physical qualification unit matrix is incomplete or not exact-qualified")
        observed.add(key)
    if observed != expected_units:
        raise ValueError("Prior four-physical qualification row/seed matrix differs")
    for phase in ("first_pass","matched_recheck"):
        total = summary.get("totals",{}).get(phase,{})
        if any(type(total.get(n)) is not int or total[n] != value for n,value in
               {"comparisons":128,"passed":128,"failed":0,"normalized_output_bit_mismatches":0,
                "updated_residual_bit_mismatches":0}.items()):
            raise ValueError("Positive four-warp both-output pass/recheck totals differ")
    matched = summary.get("matched_predecessor")
    if (not isinstance(matched, dict) or any(matched.get(n) is not True for n in
            ("all_matched","C_reference_all_matched","new_candidate_all_matched"))):
        raise ValueError("Positive four-warp report lacks exact candidate and matched C-reference evidence")
    expected_codegen = validate_codegen_identity(registration["qualified_candidate_codegen"])
    codegens,observed_codegen = summary.get("candidate_codegen_by_unit"),set()
    if not isinstance(codegens,list) or len(codegens) != 16:
        raise ValueError("Positive four-warp compilation grid is incomplete")
    for metadata in codegens:
        key = metadata.get("rows"),metadata.get("seed")
        actual = dict(num_warps=metadata.get("num_warps"),n_regs=metadata.get("n_regs"),n_spills=metadata.get("n_spills"),
                      artifact_sha256={n:metadata.get("artifact_sha256",{}).get(n) for n in ("ptx","cubin")})
        if key not in expected_units or key in observed_codegen or actual != expected_codegen:
            raise ValueError("Positive four-warp compiled identity/resources differ from the frozen performance prerequisite")
        observed_codegen.add(key)
    if summary.get("candidate_binary_identities") != [expected_codegen["artifact_sha256"]["cubin"]]:
        raise ValueError("Positive qualification has an unexpected candidate binary identity set")


def _bytes(value, label):
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    raise ValueError(label + " must be supplied as bytes or text")


def validate_positive_pipeline_summary(summary: dict, primary_csv, report_bytes, final_review: dict,
                                       registration: dict, *, summary_bytes=None,
                                       final_review_bytes=None) -> dict:
    """Pure offline prerequisite gate for the prior complete 18-unit pipeline.

    The caller binds each supplied artifact to a publication/Git revision and
    local input inventory. This function checks the science-facing summary,
    all six P1 ratios, prose/report hashes, and the internal review contract.
    It performs no Git, SSH, runtime import, or device query.
    """
    summary_raw = _bytes(summary_bytes, "summary.json") if summary_bytes is not None else canonical(summary)
    review_raw = _bytes(final_review_bytes, "FINAL_REVIEW.json") if final_review_bytes is not None else canonical(final_review)
    primary_raw = _bytes(primary_csv, "primary.csv")
    report_raw = _bytes(report_bytes, "REPORT.md")
    inventory = summary.get("inputs_sha256")
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("Prior pipeline summary must list its exact input SHA-256 inventory")
    inventory_hash = sha(canonical(inventory))
    expected_review = {
        "schema_version": 1,
        "study_id": "four-physical-current-c-buffer-pipeline-20261201",
        "data_revision": registration.get("prior_pipeline_data_revision"),
        "summary_sha256": registration.get("prior_pipeline_summary_sha256"),
        "primary_sha256": registration.get("prior_pipeline_primary_sha256"),
        "report_sha256": registration.get("prior_pipeline_report_sha256"),
        "inputs_sha256_sha256": inventory_hash,
        "review_kind": "internal_model_review",
        "reporter_sha256": registration.get("prior_pipeline_reporter_sha256"),
    }
    if (not isinstance(summary, dict) or summary.get("schema_version") != 1
            or summary.get("study_id") != expected_review["study_id"]
            or summary.get("dataset_state") != "complete"
            or summary.get("registered") is not True
            or summary.get("registered_timing_units") != 18
            or summary.get("successful_timing_units") != 18
            or summary.get("registered_periods") != 72
            or summary.get("observed_admitted_periods") != 72
            or summary.get("timing_state") != "complete"
            or sha(summary_raw) != registration.get("prior_pipeline_summary_sha256")
            or sha(primary_raw) != registration.get("prior_pipeline_primary_sha256")
            or sha(report_raw) != registration.get("prior_pipeline_report_sha256")
            or sha(review_raw) != registration.get("prior_pipeline_final_review_sha256")
            or not isinstance(final_review, dict)
            or any(final_review.get(name) != value for name, value in expected_review.items())):
        raise ValueError("Prior pipeline is not a complete, hash-bound, reviewed 18-unit publication")
    checks = final_review.get("checks")
    required_checks = ("offline_report_reproduction", "all_input_hashes", "source_pins",
                       "internal_independent_recompute", "relocated_without_git_or_lab")
    if not isinstance(checks, dict) or any(checks.get(name) is not True for name in required_checks):
        raise ValueError("Prior pipeline final review has not passed all offline/source/recompute checks")
    if summary.get("source", {}).get("pipeline_pin_sha256") != registration.get("prior_pipeline_pin_sha256"):
        raise ValueError("Prior pipeline source pin hash differs from registration")
    if summary.get("source", {}).get("qualification_revision") != registration.get("prior_pipeline_controller_revision"):
        raise ValueError("Prior pipeline controller revision differs from registration")
    if sha(canonical(summary.get("source", {}).get("controller"))) != registration.get("prior_pipeline_controller_sha256"):
        raise ValueError("Prior pipeline controller map differs from registration")
    if inventory.get(registration.get("prior_pipeline_reporter_path")) != registration.get("prior_pipeline_reporter_sha256"):
        raise ValueError("Prior pipeline reporter source hash differs from registration")
    if not isinstance(final_review.get("scope"), str) or not final_review["scope"]:
        raise ValueError("Prior pipeline final review must state its bounded scope")
    try:
        rows = list(csv.DictReader(io.StringIO(primary_raw.decode("utf-8"))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Prior pipeline primary CSV is invalid") from exc
    p1 = [row for row in rows if row.get("pool") == "1"]
    if len(p1) != 6:
        raise ValueError("Prior pipeline primary.csv must contain six P1 seed rows")
    seed_rows = {}
    for row in p1:
        try:
            seed = int(row["seed"])
            wall = float(row["wall_ratio_B_over_A"])
            event = float(row["cuda_ratio_B_over_A"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Prior pipeline P1 primary rows lack finite per-seed wall/event ratios") from exc
        if (seed in seed_rows or seed not in range(7101, 7107)
                or row.get("complete", "").lower() != "true"
                or not _finite_number(wall) or not _finite_number(event)
                or wall < 0.995 or event < 0.995):
            raise ValueError("Every prior P1 seed must be complete with wall/event ratios >= 0.995")
        seed_rows[seed] = {"wall_ratio_B_over_A": wall, "cuda_ratio_B_over_A": event}
    if set(seed_rows) != set(range(7101, 7107)):
        raise ValueError("Prior pipeline P1 seed grid differs from the six registered seeds")
    declared = registration.get("prior_pipeline_p1_gate")
    if declared is not None and _normalize_seed_ratio_map(declared) != seed_rows:
        raise ValueError("Registered prior P1 gate differs from primary.csv values")
    return {"study_id": expected_review["study_id"], "dataset_state": "complete",
            "summary_sha256": sha(summary_raw), "primary_sha256": sha(primary_raw),
            "report_sha256": sha(report_raw), "review_sha256": sha(review_raw),
            "inputs_sha256_sha256": inventory_hash, "p1_seed_ratios": seed_rows}


def verify_prior_pipeline_prerequisite(plan: dict, *, root: Path = ROOT) -> dict:
    """Bind the completed prior 18-unit result and every declared input to Git/local bytes."""
    reg = plan["registration"]
    revision = _hex(reg["prior_pipeline_publication_revision"], 40, "prior pipeline publication revision")
    names = {
        "summary": reg["prior_pipeline_summary_path"],
        "primary": reg["prior_pipeline_primary_path"],
        "report": reg["prior_pipeline_report_path"],
        "review": reg["prior_pipeline_final_review_path"],
        "reporter": reg["prior_pipeline_reporter_path"],
    }
    expected_hashes = {
        "summary": reg["prior_pipeline_summary_sha256"],
        "primary": reg["prior_pipeline_primary_sha256"],
        "report": reg["prior_pipeline_report_sha256"],
        "review": reg["prior_pipeline_final_review_sha256"],
        "reporter": reg["prior_pipeline_reporter_sha256"],
    }
    raw = {}
    for label, name in names.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Prior pipeline evidence path is unsafe: " + label)
        data = _git_blob(root, revision, name)
        if (root / path).read_bytes() != data or sha(data) != expected_hashes[label]:
            raise ValueError("Prior pipeline publication/local evidence bytes differ: " + label)
        raw[label] = data
    summary = json.loads(raw["summary"])
    final_review = json.loads(raw["review"])
    if summary.get("source", {}).get("qualification_revision") != reg["prior_pipeline_controller_revision"]:
        raise ValueError("Prior pipeline controller revision differs from registration")
    if summary.get("source", {}).get("pipeline_pin_sha256") != reg["prior_pipeline_pin_sha256"]:
        raise ValueError("Prior pipeline source pin differs from registration")
    if sha(canonical(summary.get("source", {}).get("controller"))) != reg["prior_pipeline_controller_sha256"]:
        raise ValueError("Prior pipeline controller map differs from registration")
    if summary.get("inputs_sha256", {}).get(reg["prior_pipeline_reporter_path"]) != reg["prior_pipeline_reporter_sha256"]:
        raise ValueError("Prior pipeline reporter differs from registration")
    source_sha = sha(canonical(summary.get("source")))
    if source_sha != reg["prior_pipeline_source_summary_sha256"]:
        raise ValueError("Prior pipeline source summary differs from registration")
    inventory = summary.get("inputs_sha256")
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("Prior pipeline has no complete source/input inventory")
    for name, digest in inventory.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not isinstance(digest, str):
            raise ValueError("Prior pipeline input inventory contains an unsafe entry")
        literal = _git_blob(root, revision, name)
        if sha(literal) != digest or (root / path).read_bytes() != literal:
            raise ValueError("Prior pipeline declared input differs from publication/local bytes: " + name)
    if reg["prior_pipeline_timing_pin_sha256"] not in inventory.values():
        raise ValueError("Prior pipeline timing pin is not represented in its published input inventory")
    gate = validate_positive_pipeline_summary(summary, raw["primary"], raw["report"], final_review, reg,
                                              summary_bytes=raw["summary"], final_review_bytes=raw["review"])
    if final_review.get("data_revision") != reg["prior_pipeline_data_revision"] or gate["review_sha256"] != reg["prior_pipeline_final_review_sha256"]:
        raise ValueError("Prior pipeline final review is not bound to the publication")
    if reg.get("prior_pipeline_p1_gate") is not None:
        if _normalize_seed_ratio_map(reg["prior_pipeline_p1_gate"]) != gate["p1_seed_ratios"]:
            raise ValueError("Registered P1 gate differs from the audited six-seed ratios")
    return {"raw": raw, "summary": summary, "final_review": final_review,
            "gate": gate, "summary_sha256": sha(raw["summary"])}


def _git_blob(root: Path, revision: str, name: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), "cat-file", "blob", revision + ":" + name],
                          check=True, capture_output=True, timeout=30).stdout


def verify_positive_prerequisite(plan: dict, *, root: Path = ROOT) -> dict:
    """Authenticate the future positive four-warp publication before imports.

    Legacy ablation_* / matched_audit API labels refer only to this NEW
    qualification, never permission to reuse an eight-warp result.
    """
    require_registered(plan)
    reg = plan["registration"]
    publication = reg["prior_ablation_publication_revision"]
    names = {"summary":reg["prior_ablation_summary_path"], "audit":reg["matched_predecessor_path"],
             "pin":"results/current-four-physical-qualification/SOURCE_PIN.json",
             "identity":"results/current-four-physical-qualification/SOURCE_IDENTITY.json",
             "manifest":"results/current-four-physical-qualification/BUILD_MANIFEST.json",
             "report":reg["prior_qualification_report_path"]}
    expected = {"summary":reg["prior_ablation_summary_sha256"],"audit":reg["matched_predecessor_sha256"],
                "pin":reg["prior_ablation_source_pin_sha256"],"manifest":reg["prior_ablation_manifest_sha256"],
                "report":reg["prior_qualification_report_sha256"]}
    raw = {}
    for label,name in names.items():
        data = _git_blob(root,publication,name)
        if (root/name).read_bytes() != data or (label in expected and sha(data) != expected[label]):
            raise ValueError("Positive four-physical publication/local bytes differ: "+label)
        raw[label] = data
    summary,audit,pin,identity_doc = (json.loads(raw[n]) for n in ("summary","audit","pin","identity"))
    identity = identity_doc.get("source_identity",identity_doc)
    if (pin.get("study_id") != "current-vllm-four-physical-qualification-20261201"
            or pin.get("qualification_revision") != reg["prior_ablation_qualification_revision"]
            or pin.get("extension_sha256") != reg["prior_ablation_extension_sha256"]
            or pin.get("build_manifest_sha256") != reg["prior_ablation_manifest_sha256"]
            or pin.get("source_identity_sha256") != reg["prior_qualification_source_identity_sha256"]
            or sha(canonical(identity)) != reg["prior_qualification_source_identity_sha256"]
            or sha(canonical(pin.get("controller"))) != reg["prior_ablation_controller_sha256"]
            or summary.get("source",{}).get("controller") != pin.get("controller")):
        raise ValueError("Positive qualification source/build/controller identity differs")
    validate_positive_ablation_summary(summary,reg)
    if audit != summary["matched_predecessor"] or audit.get("all_matched") is not True:
        raise ValueError("Positive qualification standalone matched audit differs")
    prior_pipeline = verify_prior_pipeline_prerequisite(plan, root=root)
    return dict(raw=raw,summary=summary,source_identity=identity,prior_pipeline=prior_pipeline)


def _pipeline_pin(root: Path, pin_path: Path, plan: dict) -> dict:
    data = pin_path.read_bytes()
    pin = json.loads(data)
    if (pin.get("schema_version") != 1 or pin.get("study_id") != STUDY_ID
            or pin.get("plan_sha256") != sha(PLAN_PATH.read_bytes())
            or pin.get("prior_ablation_summary_sha256") != plan["registration"]["prior_ablation_summary_sha256"]):
        raise ValueError("Pipeline source pin has the wrong study ID")
    revision = _hex(pin.get("qualification_revision"), 40, "pipeline qualification revision")
    controller = pin.get("controller")
    if not isinstance(controller, dict) or set(controller) != set(CONTROL_NAMES):
        raise ValueError("Pipeline source pin omits protocol/controller files")
    for name, digest in controller.items():
        _hex(digest, 64, "controller hash")
        literal = _git_blob(root, revision, name)
        if sha(literal) != digest or (root / name).read_bytes() != literal:
            raise ValueError("Pipeline controller bytes differ from their literal Git pin: " + name)
    return pin


def pipeline_pin_identity(plan: dict, pin_path: Path, *, root: Path = ROOT) -> dict:
    """CPU-only controller-pin check for campaign binding; does not mint a runtime seal."""
    require_registered(plan)
    path = Path(pin_path).resolve()
    pin = _pipeline_pin(root, path, plan)
    return {"pipeline_pin_sha256": sha(path.read_bytes()), "qualification_revision": pin["qualification_revision"],
            "controller": pin["controller"], "plan_sha256": pin["plan_sha256"]}


def validate_timing_pin(plan: dict, pin_path: Path, *, eligibility_sha256: str, root: Path = ROOT) -> dict:
    """Check pilot-frozen work before any held-out timing unit is admitted."""
    data = Path(pin_path).resolve().read_bytes()
    pin = json.loads(data)
    publication = _hex(pin.get("pilot_publication_revision"), 40, "pilot publication revision")
    pilot_path = pin.get("pilot_record_path")
    pilot_digest = _hex(pin.get("pilot_record_sha256"), 64, "pilot record hash")
    path = Path(pilot_path) if isinstance(pilot_path, str) else Path("/")
    if path.is_absolute() or ".." in path.parts or not str(path).startswith("results/current-four-energy-p1/"):
        raise ValueError("Pilot record path must be a safe repository results path")
    pilot_bytes = (root / path).read_bytes()
    published_pilot = _git_blob(root, publication, str(path))
    if sha(pilot_bytes) != pilot_digest or pilot_bytes != published_pilot:
        raise ValueError("Pilot record bytes differ from their published Git object")
    pilot = json.loads(pilot_bytes)
    validate_completed_record(plan, pilot, mode="pilot", pool=None, seed=7300)
    if (pilot.get("status") != "qualified" or pilot.get("gate_passed") is not True
            or pilot.get("supervisor_returncode") != 0):
        raise ValueError("Held-out timing requires a positively qualified pilot closed with return code zero")
    if pin.get("pilot_public_proof") != pilot.get("public_proof"):
        raise ValueError("Pilot public proof differs from the timing pin")
    projections = pin.get("condition_projections")
    expected_projections = []
    event_medians, wall_medians = [], []
    for condition in pilot["pilot_conditions"]:
        event_median = statistics.median(sample["cuda_event_seconds"] for sample in condition["samples"])
        wall_median = statistics.median(sample["wall_seconds"] for sample in condition["samples"])
        event_medians.append(event_median)
        wall_medians.append(wall_median)
        expected_projections.append(dict(backend=condition["backend"], pool=condition["pool"],
                                         median_cuda_event_seconds=event_median, median_wall_seconds=wall_median))
    expected_bursts = math.ceil(30.0 / min(event_medians))
    for projection in expected_projections:
        projection["projected_cuda_event_seconds"] = expected_bursts * projection["median_cuda_event_seconds"]
        projection["projected_wall_seconds"] = expected_bursts * projection["median_wall_seconds"]
    expected_fastest_event = expected_bursts * min(event_medians)
    expected_slowest_wall = expected_bursts * max(wall_medians)
    bursts = pin.get("replay_bursts_per_period")
    fastest_event = pin.get("fastest_projected_cuda_event_seconds")
    slowest_wall = pin.get("slowest_projected_wall_seconds")
    if not _finite_number(fastest_event) or not _finite_number(slowest_wall):
        raise ValueError("Timing pin projected durations must be finite numbers")
    if (pin.get("schema_version") != 1 or pin.get("study_id") != STUDY_ID
            or pin.get("state") != "frozen" or pin.get("plan_sha256") != sha(PLAN_PATH.read_bytes())
            or pin.get("eligibility_sha256") != eligibility_sha256 or pin.get("pilot_seed") != 7300
            or pin.get("pool_sizes") != plan["tensor"]["pool_sizes"]
            or projections != expected_projections
            or type(bursts) is not int or bursts != expected_bursts
            or abs(float(fastest_event) - expected_fastest_event) > 1e-9
            or abs(float(slowest_wall) - expected_slowest_wall) > 1e-9
            or pilot.get("public_proof", {}).get("eligibility_sha256") != eligibility_sha256
            or fastest_event < 30
            or slowest_wall > 90):
        raise ValueError("Timing pin fails the frozen pilot identity or event-target/wall-cap rule")
    return {"sha256": sha(data), "replay_bursts_per_period": bursts, "pin": pin,
            "pilot_record_sha256": pilot_digest, "pilot_publication_revision": publication}


def validate_completed_record(plan: dict, record: dict, *, mode: str, pool, seed: int,
                              replay_bursts_per_period: int | None = None) -> None:
    """Pure-JSON admission for a closed unit; no runtime or device imports."""
    if not isinstance(record, dict) or record.get("study_id") != STUDY_ID or record.get("mode") != mode:
        raise ValueError("Worker result identity differs from its registered unit")
    if (mode not in ("pilot", "timing") or record.get("pool") != pool or record.get("seed") != seed
            or record.get("supervisor_closed") is not True):
        raise ValueError("Worker result is not a closed registered unit")
    status = record.get("status")
    if status == "numerical_rejection":
        if record.get("gate_passed") is not False or not isinstance(record.get("rejection_stage"), str):
            raise ValueError("Numerical rejection must preserve a named failure stage")
        return
    if status == "energy_inconclusive":
        reason = record.get("inconclusive_reason")
        if (record.get("gate_passed") is not False or not isinstance(reason, str) or not reason
                or record.get("energy_admitted") is not False):
            raise ValueError("Energy-inconclusive result must preserve a terminal reason and failed gate")
        periods = record.get("periods", [])
        if not isinstance(periods, list) or len(periods) > 4:
            raise ValueError("Energy-inconclusive result has an invalid partial period list")
        for index, period in enumerate(periods):
            if (not isinstance(period, dict) or period.get("index") != index
                    or period.get("energy_admission", {}).get("status") not in ("valid", "inconclusive")):
                raise ValueError("Energy-inconclusive result must preserve ordered completed-period evidence")
        return
    expected_status = "qualified" if mode == "pilot" else "measured"
    if status != expected_status or record.get("gate_passed") is not True:
        raise ValueError("Successful worker result lacks a closed exactness gate")
    checks = record.get("validation", {})
    if (checks.get("reference_outputs_bit_exact") is not True
            or checks.get("active_pool_outputs_bit_exact") is not True
            or checks.get("source_hashes_stable") is not True
            or checks.get("source_pointers_stable") is not True
            or checks.get("graph_topology_valid") is not True):
        raise ValueError("Successful result lacks exactness, immutability, or graph checks")
    import energy_counter
    if mode == "pilot":
        if pool is not None or seed != 7300 or record.get("periods"):
            raise ValueError("Pilot unit must be seed 7300, no pool and no held-out periods")
        support = record.get("counter_support_qualification", {})
        probe = record.get("energy_counter_probe")
        closing = support.get("closing")
        if (not isinstance(probe, dict) or not isinstance(closing, dict)
                or support.get("status") != "valid" or support.get("opening") != probe
                or support.get("closing_status") != energy_counter.reading_status(closing)
                or energy_counter.reading_status(probe).get("status") != "valid"
                or energy_counter.reading_status(closing).get("status") != "valid"
                or type(probe.get("energy_mj")) is not int or type(closing.get("energy_mj")) is not int
                or type(probe.get("timestamp_us")) is not int or type(closing.get("timestamp_us")) is not int
                or closing["energy_mj"] <= probe["energy_mj"] or closing["timestamp_us"] <= probe["timestamp_us"]):
            raise ValueError("Pilot must prove raw field83 status, timestamp, and mJ advancement")
        support_calls = 8 * 8 * 1152
        if (support.get("replay_bursts") != 8 or support.get("graph_replays") != 64
                or support.get("reset_calls") != support_calls or support.get("norm_calls") != support_calls
                or support.get("normalized_rows") != support_calls * 2048):
            raise ValueError("Pilot counter-support work must be exactly eight R8 bursts")
        for key in ("pre_validation", "post_validation"):
            observed = support.get(key)
            if (not isinstance(observed, dict) or observed.get("active_pool_outputs_bit_exact") is not True
                    or observed.get("reference_outputs_bit_exact") is not True
                    or observed.get("source_hashes_stable") is not True
                    or observed.get("source_pointers_stable") is not True):
                raise ValueError("Pilot counter-support work requires exact pre/post source and output validation")
        conditions = record.get("pilot_conditions")
        if not isinstance(conditions, list) or len(conditions) != 2:
            raise ValueError("Pilot must cover current-C and candidate at P1")
        keys = set()
        for condition in conditions:
            key = (condition.get("backend"), condition.get("pool"))
            samples = condition.get("samples")
            if (key in keys or key not in (("A", 1), ("B", 1))
                    or not isinstance(samples, list) or len(samples) != 5):
                raise ValueError("Pilot requires two unique P1 conditions with five samples each")
            for sample in samples:
                if (not isinstance(sample, dict) or sample.get("replay_count") != 8
                        or not _finite_number(sample.get("wall_seconds")) or sample["wall_seconds"] <= 0
                        or not _finite_number(sample.get("cuda_event_seconds")) or sample["cuda_event_seconds"] <= 0):
                    raise ValueError("Pilot samples must be finite positive one-R8 wall/event observations")
            keys.add(key)
        if keys != {("A", 1), ("B", 1)}:
            raise ValueError("Pilot P1 condition grid is incomplete")
        derived = derive_pilot_work(conditions)
        calibration = record.get("calibration")
        if calibration != derived:
            raise ValueError("Pilot calibration differs from the frozen event-target/wall-cap rule")
        return
    if pool != 1:
        raise ValueError("Only registered P1 timing is in scope")
    if type(replay_bursts_per_period) is not int or replay_bursts_per_period <= 0:
        raise ValueError("A positive pilot-frozen replay burst count is required")
    periods = record.get("periods")
    order = plan["timing"]["order_balance"].get(str(seed), {}).get("backend_order")
    if not isinstance(periods, list) or len(periods) != 4 or order not in ("ABBA", "BAAB"):
        raise ValueError("Timing unit requires the four frozen ABBA/BAAB P1 periods")
    for index, period in enumerate(periods):
        expected_calls = replay_bursts_per_period * 8 * 1152
        if (not isinstance(period, dict) or period.get("index") != index or period.get("backend") != order[index]
                or period.get("replay_bursts") != replay_bursts_per_period
                or period.get("graph_replays") != replay_bursts_per_period * 8
                or period.get("reset_calls") != expected_calls or period.get("norm_calls") != expected_calls
                or period.get("normalized_rows") != expected_calls * 2048
                or not _finite_number(period.get("wall_seconds")) or period["wall_seconds"] <= 0
                or not _finite_number(period.get("cuda_event_seconds")) or period["cuda_event_seconds"] <= 0
                or period.get("validation", {}).get("active_pool_outputs_bit_exact") is not True):
            raise ValueError("Timing period differs from fixed-work order, counts, or exactness checks")
        if type(period.get("observer_pid")) is not int or period.get("work_clock") != "time.perf_counter_ns":
            raise ValueError("Timing period lacks the registered worker identity and clock")
        for snapshot_key, admission_key in (("resource_before", "resource_admission_before"),
                                             ("resource_after", "resource_admission_after")):
            observed = period.get(admission_key)
            recomputed = energy_counter.resource_process_admissible(period.get(snapshot_key),
                                                                      own_pid=period["observer_pid"])
            if not isinstance(observed, dict) or observed != recomputed or observed.get("eligible") is not True:
                raise ValueError("Timing period lacks recomputable clear before/after process admission")
        if period.get("energy_admission", {}).get("status") != "valid":
            raise ValueError("Timing period lacks an admissible primary energy pair")
        assessment = energy_counter.validate_pair(period.get("energy_opening"), period.get("energy_closing"),
            period.get("work_start_ns"), period.get("work_end_ns"), expected_rows=expected_calls * 2048,
            max_padding_ns=50_000_000)
        actual = period.get("energy")
        if (assessment.get("status") != "valid" or not isinstance(actual, dict)
                or actual.get("status") != "valid" or actual.get("delta_mj") != assessment.get("delta_mj")
                or actual.get("timestamp_padding_ns") != assessment.get("timestamp_padding_ns")
                or actual.get("sensitivity") != assessment.get("sensitivity")):
            raise ValueError("Timing period energy assessment does not reproduce from raw field83 endpoints")
    if record.get("performance_collection") is not True or record.get("energy_admitted") is not True:
        raise ValueError("Timing result must explicitly admit performance and field83 energy collection")
    telemetry = record.get("telemetry")
    if not isinstance(telemetry, dict) or telemetry.get("status") != "endpoint_and_boundary_snapshots":
        raise ValueError("Timing result lacks the registered endpoint/resource snapshot scope")


def prepare(plan: dict, args, *, root: Path = ROOT) -> PreparedPipeline:
    """CPU-only gates. Expected args: source_pin, pipeline_pin, build_manifest,
    extension, upstream_source, ablation_summary, matched_audit and timing_pin.
    `source_pin` is the four-physical qualification pin; `pipeline_pin` is this
    study's controller pin. The upstream source is a directory, not a file.
    """
    require_registered(plan)
    prerequisite = verify_positive_prerequisite(plan,root=root)
    prior_pipeline = prerequisite["prior_pipeline"]
    reg = plan["registration"]
    pipeline_pin = Path(args.pipeline_pin).resolve()
    pin = _pipeline_pin(root, pipeline_pin, plan)
    ablation_pin_path = Path(args.source_pin).resolve()
    build_manifest_path = Path(args.build_manifest).resolve()
    extension_path = Path(args.extension).resolve()
    upstream_path = Path(args.upstream_source).resolve()
    summary_path = Path(args.ablation_summary).resolve()
    audit_path = Path(args.matched_audit).resolve()
    for path in (ablation_pin_path, build_manifest_path, extension_path, summary_path, audit_path):
        if not path.is_file():
            raise ValueError("A required predecessor evidence file is missing: " + str(path))
    if not upstream_path.is_dir():
        raise ValueError("Pinned upstream source must be an existing directory")
    ablation_pin_bytes = ablation_pin_path.read_bytes()
    manifest_bytes = build_manifest_path.read_bytes()
    extension_bytes = extension_path.read_bytes()
    summary_bytes = summary_path.read_bytes()
    audit_bytes = audit_path.read_bytes()
    if (sha(ablation_pin_bytes) != reg["prior_ablation_source_pin_sha256"]
            or sha(manifest_bytes) != reg["prior_ablation_manifest_sha256"]
            or sha(extension_bytes) != reg["prior_ablation_extension_sha256"]
            or sha(summary_bytes) != reg["prior_ablation_summary_sha256"]
            or sha(audit_bytes) != reg["matched_predecessor_sha256"]):
        raise ValueError("Predecessor source/build/result bytes differ from their registered hashes")
    summary_name = reg["prior_ablation_summary_path"]
    published_summary = _git_blob(root, reg["prior_ablation_publication_revision"], summary_name)
    if published_summary != summary_bytes or (root / summary_name).read_bytes() != published_summary:
        raise ValueError("Positive ablation summary differs from its published Git object")
    matched_name = reg["matched_predecessor_path"]
    published_audit = _git_blob(root, reg["prior_ablation_publication_revision"], matched_name)
    if published_audit != audit_bytes or (root / matched_name).read_bytes() != published_audit:
        raise ValueError("Standalone predecessor audit differs from its published Git object")
    summary, audit = json.loads(summary_bytes), json.loads(audit_bytes)
    validate_positive_ablation_summary(summary, reg)
    if audit != summary["matched_predecessor"] or audit.get("all_matched") is not True:
        raise ValueError("Standalone predecessor audit differs from published all-matched summary")
    if (summary.get("source", {}).get("qualification_revision") != reg.get("prior_ablation_qualification_revision")
            or sha(canonical(json.loads(ablation_pin_bytes).get("controller"))) != reg["prior_ablation_controller_sha256"]
            or pin.get("prior_ablation_summary_sha256") != reg["prior_ablation_summary_sha256"]):
        raise ValueError("Ablation controller/qualification provenance differs from reviewed registration")

    # Validate all source-pinned contract/controller bytes before importing any
    # original-study Python. `frozen_gate` repeats these checks after import.
    prior_controller = summary.get("source", {}).get("controller")
    ablation_pin = json.loads(ablation_pin_bytes)
    revision = reg["prior_ablation_qualification_revision"]
    if not isinstance(prior_controller, dict) or ablation_pin.get("controller") != prior_controller:
        raise ValueError("Ablation source pin controller differs from the published summary")
    for name, digest in prior_controller.items():
        _hex(digest, 64, "prior controller hash")
        literal = _git_blob(root, revision, name)
        if sha(literal) != digest or (root / name).read_bytes() != literal:
            raise ValueError("Original ablation controller changed before its contract import: " + name)

    spec = importlib.util.spec_from_file_location(
        "four_physical_contract_for_pipeline", root / "experiments/current-four-physical-qualification/contract.py")
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the source-pinned four-physical qualification CPU contract")
    ablation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ablation)
    ablation_plan = ablation.load_plan()
    sources = ablation.source_identity(ablation_plan, upstream_path, root)
    build = ablation.check_build(ablation_plan, build_manifest_path, extension_path, sources)
    proof = ablation.frozen_gate(ablation_plan, ablation_pin_path, build, sources, root)
    gpu = build["manifest"]["gpu"]
    if (gpu["uuid"] != reg["required_gpu_uuid"] or gpu["driver"] != reg["required_gpu_driver"]
            or build["extension"]["sha256"] != plan["operator"]["extension_sha256"]):
        raise ValueError("Reviewed qualification H100 UUID/driver/extension differs from pipeline requirement")
    eligibility = sha(canonical({"summary": sha(summary_bytes), "matched_audit": sha(audit_bytes),
                                 "ablation_pin": sha(ablation_pin_bytes), "manifest": sha(manifest_bytes),
                                 "extension": sha(extension_bytes), "pipeline_pin": sha(pipeline_pin.read_bytes()),
                                 "prior_pipeline_summary_sha256": prior_pipeline["summary_sha256"],
                                 "ablation_proof": dict(proof.identity)}))
    if args.mode == "pilot":
        if args.seed != 7300 or args.pool is not None or args.timing_pin is not None:
            raise ValueError("Pilot mode requires seed 7300, no pool, and no timing pin")
        timing_hash = None
    elif args.mode == "timing":
        if args.seed not in plan["timing"]["heldout_seeds"] or args.pool not in plan["tensor"]["pool_sizes"]:
            raise ValueError("Timing mode requires a registered held-out seed and pool")
        timing = validate_timing_pin(plan, Path(args.timing_pin), eligibility_sha256=eligibility, root=root)
        if timing["pin"].get("pilot_public_proof") != {
                "plan_sha256": sha(canonical(plan)), "eligibility_sha256": eligibility,
                "pipeline_pin_sha256": sha(pipeline_pin.read_bytes()),
                "ablation_pin_sha256": sha(ablation_pin_bytes), "manifest_sha256": sha(manifest_bytes),
                "extension_sha256": sha(extension_bytes), "source_identity": sources,
                "manifest": build["manifest"],
                "prior_pipeline_summary_sha256": prior_pipeline["summary_sha256"],
                "timing_pin_sha256": None}:
            raise ValueError("Published pilot was prepared from different scientific inputs")
        timing_hash = timing["sha256"]
    else:
        raise ValueError("Unknown pipeline mode")
    return PreparedPipeline(
        plan_sha256=sha(canonical(plan)), eligibility_sha256=eligibility,
        pipeline_pin_sha256=sha(pipeline_pin.read_bytes()), ablation_pin_sha256=sha(ablation_pin_bytes),
        manifest_sha256=sha(manifest_bytes), extension_sha256=sha(extension_bytes),
        prior_pipeline_summary_sha256=prior_pipeline["summary_sha256"],
        source_identity=sources, manifest=build["manifest"], prior_controller=prior_controller,
        timing_pin_sha256=timing_hash, _seal=_SEAL)


def require_prepared(prepared: PreparedPipeline, plan: dict) -> dict:
    if (not isinstance(prepared, PreparedPipeline) or prepared._seal is not _SEAL
            or prepared.plan_sha256 != sha(canonical(plan))):
        raise ValueError("Only this process's verified protocol capability may enter runtime")
    return {"plan_sha256": prepared.plan_sha256, "eligibility_sha256": prepared.eligibility_sha256,
            "pipeline_pin_sha256": prepared.pipeline_pin_sha256, "ablation_pin_sha256": prepared.ablation_pin_sha256,
            "manifest_sha256": prepared.manifest_sha256, "extension_sha256": prepared.extension_sha256,
            "prior_pipeline_summary_sha256": prepared.prior_pipeline_summary_sha256,
            "timing_pin_sha256": prepared.timing_pin_sha256,
            "source_identity": prepared.source_identity, "manifest": prepared.manifest}


def load_qualification_helpers(prepared: PreparedPipeline, plan: dict):
    """Load source-pinned original numerical helpers after worker guards are armed.

    The returned module exposes original source helpers. Its `load_candidate`
    function resolves the already-pinned historical helpers and late-rounding
    four-physical candidate from the predecessor study. This function does not import Torch
    or query a device.
    """
    require_prepared(prepared, plan)
    for name, digest in prepared.prior_controller.items():
        literal = _git_blob(ROOT, plan["registration"]["prior_ablation_qualification_revision"], name)
        if sha(literal) != digest or (ROOT / name).read_bytes() != literal:
            raise ValueError("Pinned original qualification helper changed before runtime import: " + name)
    directory = ROOT / "experiments/current-four-physical-qualification"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ValueError("Cannot load source-pinned qualification helper " + str(path))
        module = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    contract = load("_pipeline_prior_contract", directory / "contract.py")
    fixtures = load("_pipeline_prior_fixtures", directory / "fixtures.py")
    gpu = load("_pipeline_prior_gpu_lock", directory / "gpu_lock.py")
    aliases = {"contract": contract, "fixtures": fixtures, "gpu_lock": gpu}
    import sys
    previous = {name: sys.modules.get(name) for name in aliases}
    try:
        sys.modules.update(aliases)
        return load("_pipeline_prior_qualification", directory / "qualification.py")
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
