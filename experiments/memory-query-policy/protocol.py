"""CPU-only registration, eligibility and prepared-capability gates.

No Torch, CUDA, SSH, driver, or GPU imports occur here. A runtime capability
requires the registered plan and all literal source/build/predecessor pins.
"""

from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "plan.json"
STUDY_ID = "matched-process-memory-query-policy-20261202"
CONTROL_NAMES = tuple("experiments/memory-query-policy/" + name for name in ('PLAN.md', 'plan.json', 'protocol.py', 'runtime.py', 'reset_kernel.py', 'graph_metadata.py', 'cli.py', 'gpu_lock.py', 'campaign.py', 'stream_contract.py', 'nvml_reader.py', 'event_log.py', 'owned_child.py', 'sampler_guard.py', 'sampler_core.py', 'thread_adapter.py', 'sampler_entry.py', 'process_adapter.py', 'sampler_capability.py', 'sampler_metrics.py', 'native_qualification.py', 'lifecycle_fixture.py', 'sampler_session.py', 'native_proof.py', 'coverage.py'))
RESET_CODEGEN = {'num_warps': 8, 'n_regs': 18, 'n_spills': 0, 'artifact_sha256': {'ptx': '5dd08a714a58a1ccc84e7c4023dee21145d50c2aae1ab17009d61125ce23a7f7', 'cubin': '952f66b8c4627750e50d29c347ab49728e1e34f9398a101551891493f402375b'}}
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


@dataclass(frozen=True)
class PreparedPipeline:
    plan_sha256: str
    eligibility_sha256: str
    pipeline_pin_sha256: str
    ablation_pin_sha256: str
    manifest_sha256: str
    extension_sha256: str
    source_identity: dict
    manifest: dict
    prior_controller: dict
    timing_pin_sha256: str | None
    capability_scope: str
    _seal: object = field(repr=False)


def load_plan() -> dict:
    plan = json.loads(PLAN_PATH.read_bytes())
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> dict:
    order = plan.get("timing", {}).get("order_balance")
    expected_order = {
        "8101": {"pool_order": [1, 64, 1152], "backend_order": "ABBA"},
        "8102": {"pool_order": [64, 1152, 1], "backend_order": "BAAB"},
        "8103": {"pool_order": [1152, 1, 64], "backend_order": "ABBA"},
        "8104": {"pool_order": [1, 1152, 64], "backend_order": "BAAB"},
        "8105": {"pool_order": [1152, 64, 1], "backend_order": "ABBA"},
        "8106": {"pool_order": [64, 1, 1152], "backend_order": "BAAB"},
    }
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
            or plan.get("tensor", {}).get("pool_sizes") != [1, 64, 1152]
            or plan.get("tensor", {}).get("graph_pairs") != 1152
            or plan.get("tensor", {}).get("streams") != 1
            or plan.get("tensor", {}).get("pairs_per_graph_node_count") != 2304
            or plan.get("tensor", {}).get("source_input_residual_bytes") != 33554432
            or plan.get("tensor", {}).get("weight_bytes") != 8192
            or plan.get("tensor", {}).get("pool_bytes_per_tensor") != {
                "1": 16777216, "64": 1073741824, "1152": 19327352832}
            or plan.get("tensor", {}).get("total_pool_bytes_both_implementations") != 72 * (1 << 30)
            or plan.get("qualification", {}).get("compare") != ["updated_residual", "normalized_output"]
            or plan.get("qualification", {}).get("bit_mismatches_required") != 0
            or plan.get("qualification", {}).get("active_pool_validation") != "chunked comparisons bounded to 64 MiB temporary; check every slot for both implementations"
            or plan.get("qualification", {}).get("verify_source_hashes_pointers_before_and_after_each_period") is not True
            or plan.get("pilot", {}).get("seed") != 8100
            or plan.get("pilot", {}).get("replays_per_burst") != 8
            or plan.get("pilot", {}).get("burst_count") is not None
            or plan.get("pilot", {}).get("samples_per_backend_pool_condition") != 5
            or plan.get("pilot", {}).get("derive_work_rule") != "For each condition collect five one-burst wall and CUDA-event samples, each burst containing exactly eight graph replays. Set burst_count to ceil(30 / minimum condition median CUDA-event seconds), then require burst_count times maximum condition median wall seconds <= 90 seconds; pin every condition median and projected wall/event duration"
            or plan.get("timing", {}).get("heldout_seeds") != [8101, 8102, 8103, 8104, 8105, 8106]
            or plan.get("timing", {}).get("units") != 18
            or plan.get("timing", {}).get("periods_per_unit") != 4
            or plan.get("timing", {}).get("order_balance") != expected_order
            or plan.get("timing", {}).get("total_periods") != 72
            or plan.get("timing", {}).get("estimated_measured_cuda_minutes") != [36, 108]
            or plan.get("timing", {}).get("cuda_end_event_blocking") is not True
            or plan.get("timing", {}).get("same_replay_work_all_conditions") is not True
            or plan.get("timing", {}).get("replays_per_burst") != 8
            or plan.get("timing", {}).get("wall_and_cuda_event_throughput") is not True
            or plan.get("timing", {}).get("cpu_scope") != "calling-thread loop including inter-burst bookkeeping"
            or plan.get("timing", {}).get("performance_collection") is not True
            or plan.get("timing", {}).get("fixed_burst_count_from_timing_pin") is not True
            or plan.get("telemetry", {}).get("nvml_interval_seconds") != 1
            or plan.get("telemetry", {}).get("nvml_required_for_unit_success") is not False
            or plan.get("telemetry", {}).get("engineering_recommendation_requires_complete_telemetry") is not True
            or plan.get("telemetry", {}).get("collect") != ["utilization", "power", "memory", "temperature"]
            or plan.get("telemetry", {}).get("pre_allocation_minimum_free_bytes") != 72 * (1 << 30) + 4 * (1 << 30) + 64 * (1 << 20) + 8192
            or plan.get("telemetry", {}).get("post_capture_minimum_free_bytes") != 4 * (1 << 30)
            or plan.get("telemetry", {}).get("auto_shrink_pool_on_resource_failure") is not False):
        raise ValueError("C-buffer pipeline plan differs from the frozen workload and factorial order")
    if type(plan.get('gpu_runtime_implemented')) is not bool:
        raise ValueError('Explicit implementation state is required')
    spec=plan.get('sampler_diagnostic',{})
    expected=dict(A='independent_process',B='independent_process',same_four_kernel_both_arms=True,
        ready_timeout_seconds=15,stop_grace_seconds=10,maximum_sampler_seconds=180,coverage_gap_limit_seconds=1.5,
        process_periods=36,minimum_paired_throughput_ratio_both_clocks_every_pair=.99,
        native_qualification_required=True,native_qualification_path='results/memory-query-policy/native-qualification/record.json',
        include_query_end_overruns_as_separate_stricter_operational_guard=True)
    if any(spec.get(name)!=value for name,value in expected.items()):
        raise ValueError('Sampler method/lifecycle/operational design differs')
    if spec.get('profiles')!={'A':'full_scalar','B':'omit_memory_info'} or spec.get('common_required_fields')!=['utilization_percent','power_watts','temperature_c'] or spec.get('original_full_memory_criterion_kept_separate') is not True:
        raise ValueError('Explicit query profiles and separate common/full criteria required')
    if spec.get('private_sampler_storage')!='local_tmp_output_digest_uid0700':raise ValueError('Local private sampler storage is required')
    prior=spec.get('preceding_midpoint',{})
    if prior.get('path')!='results/packing-midpoint-continuation/summary.json' or prior.get('complete_units')!=18 or prior.get('complete_periods')!=144:
        raise ValueError('Explicit complete preceding midpoint design is required')
    diagnostic=spec.get('preceding_diagnostic',{})
    if diagnostic.get('path')!='results/process-sampler-diagnostic/summary.json' or diagnostic.get('complete_units')!=18 or diagnostic.get('complete_periods')!=72:
        raise ValueError('Explicit complete preceding method diagnostic required')
    registration = plan.get("registration")
    if not isinstance(registration, dict):
        raise ValueError("Explicit registration and eligibility metadata are required")
    if registration.get("prior_ablation_candidate_sha256") != plan["operator"]["candidate_kernel_sha256"]:
        raise ValueError("Registered candidate source hash differs from the declared candidate bytes")
    if registration.get('qualified_reset_codegen')!=RESET_CODEGEN:raise ValueError('Original reset binary identity differs')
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
    return plan


def require_registered(plan: dict) -> None:
    validate_plan(plan)
    if plan.get("registered") is not True:
        raise ValueError("Draft C-buffer pipeline has registered=false; runtime path is disabled")
    if plan.get('gpu_runtime_implemented') is not True:
        raise ValueError('Unfinished sampler integration has no GPU runtime capability')
    prior=plan['sampler_diagnostic']['preceding_midpoint']
    _hex(prior.get('sha256'),64,'completed midpoint summary hash')
    _hex(prior.get('publication_revision'),40,'completed midpoint publication')
    diagnostic_prior=plan['sampler_diagnostic']['preceding_diagnostic']
    _hex(diagnostic_prior.get('sha256'),64,'complete preceding diagnostic hash')
    _hex(diagnostic_prior.get('publication_revision'),40,'complete preceding diagnostic publication')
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
    )
    if any(reg.get(name) is None for name in required):
        raise ValueError("Published, reviewed eligibility metadata is incomplete")
    for name in ("prior_ablation_publication_revision", "prior_ablation_qualification_revision",
                 "prior_ablation_candidate_revision"):
        _hex(reg[name], 40, name)
    for name in ("prior_ablation_summary_sha256", "prior_ablation_source_pin_sha256",
                 "prior_ablation_manifest_sha256", "prior_ablation_controller_sha256",
                 "prior_ablation_candidate_sha256", "prior_ablation_extension_sha256",
                 "matched_predecessor_sha256", "prior_qualification_source_identity_sha256",
                 "prior_qualification_report_sha256"):
        _hex(reg[name], 64, name)
    if reg["matched_predecessor_all_matched"] is not True:
        raise ValueError("Reviewed predecessor audit must report all_matched=true")
    for name in ("prior_ablation_review_url",):
        if not str(reg[name]).startswith("https://github.com/hyscodebase/h100-rmsnorm-lab/"):
            raise ValueError("A reviewed ablation result link is required")
    for name in ("prior_ablation_summary_path", "matched_predecessor_path"):
        path = Path(reg[name])
        if path.is_absolute() or ".." in path.parts or not str(path).startswith("results/"):
            raise ValueError("Eligibility evidence path must be a safe repository results path")
    if reg["prior_qualification_report_path"] != "experiments/current-four-physical-qualification/report.py":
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


def _git_blob(root: Path, revision: str, name: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), "cat-file", "blob", revision + ":" + name],
                          check=True, capture_output=True, timeout=30).stdout


def verify_positive_prerequisite(plan: dict, *, root: Path = ROOT) -> dict:
    """Authenticate the future positive four-warp publication before imports.

    Legacy ablation_* / matched_audit API labels refer only to this NEW
    qualification, never permission to reuse an eight-warp result.
    """
    require_registered(plan)
    import native_proof
    native_proof.closed_midpoint(plan,root,published=lambda revision,name:_git_blob(root,revision,name))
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
    return dict(raw=raw,summary=summary,source_identity=identity)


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
    if path.is_absolute() or ".." in path.parts or not str(path).startswith("results/memory-query-policy/"):
        raise ValueError("Pilot record path must be a safe repository results path")
    pilot_bytes = (root / path).read_bytes()
    published_pilot = _git_blob(root, publication, str(path))
    if sha(pilot_bytes) != pilot_digest or pilot_bytes != published_pilot:
        raise ValueError("Pilot record bytes differ from their published Git object")
    pilot = json.loads(pilot_bytes)
    validate_completed_record(plan, pilot, mode="pilot", pool=None, seed=8100)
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
            or pin.get("eligibility_sha256") != eligibility_sha256 or pin.get("pilot_seed") != 8100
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
    """Pure-JSON admission check for a closed worker result; no runtime imports."""
    if not isinstance(record, dict) or record.get("study_id") != STUDY_ID or record.get("mode") != mode:
        raise ValueError("Worker result identity differs from its registered unit")
    if (record.get("pool") != pool or record.get("seed") != seed
            or record.get("status") not in ("qualified", "measured", "numerical_rejection")
            or record.get("supervisor_closed") is not True):
        raise ValueError("Worker result is not a closed registered unit")
    if record["status"] == "numerical_rejection":
        if record.get("gate_passed") is not False or not isinstance(record.get("rejection_stage"), str):
            raise ValueError("Numerical rejection must preserve a named failure stage")
        return
    expected = "qualified" if mode == "pilot" else "measured"
    if mode not in ("pilot", "timing") or record["status"] != expected or record.get("gate_passed") is not True:
        raise ValueError("Successful worker result lacks a closed exactness gate")
    checks = record.get("validation", {})
    if (checks.get("reference_outputs_bit_exact") is not True
            or checks.get("active_pool_outputs_bit_exact") is not True
            or checks.get("source_hashes_stable") is not True
            or checks.get("source_pointers_stable") is not True
            or checks.get("graph_topology_valid") is not True):
        raise ValueError("Successful result lacks exactness, immutability, or graph checks")
    if mode == "pilot":
        if pool is not None or seed != 8100 or record.get("periods"):
            raise ValueError("Pilot unit must be seed 8100, no pool and no held-out periods")
        conditions = record.get("pilot_conditions")
        if not isinstance(conditions, list) or len(conditions) != 6:
            raise ValueError("Pilot must cover both implementations and all three pools")
        keys = set()
        for condition in conditions:
            key = (condition.get("backend"), condition.get("pool"))
            samples = condition.get("samples")
            if (key in keys or key[0] not in ("A", "B") or key[1] not in plan["tensor"]["pool_sizes"]
                    or not isinstance(samples, list) or len(samples) != 5
                    or any(not isinstance(sample, dict) or sample.get("replay_count") != 8
                           or not _finite_number(sample.get("wall_seconds")) or sample["wall_seconds"] <= 0
                           or not _finite_number(sample.get("cuda_event_seconds")) or sample["cuda_event_seconds"] <= 0
                           for sample in samples)):
                raise ValueError("Pilot conditions require five valid one-R8-burst samples each")
            keys.add(key)
        if keys != {(backend, size) for backend in ("A", "B") for size in plan["tensor"]["pool_sizes"]}:
            raise ValueError("Pilot condition grid is incomplete")
        return
    if mode != "timing" or pool not in plan["tensor"]["pool_sizes"]:
        raise ValueError("Invalid timing unit")
    fixed = replay_bursts_per_period
    if type(fixed) is not int or fixed <= 0:
        raise ValueError("A positive pilot-frozen replay burst count is required")
    periods = record.get("periods")
    order = plan["timing"]["order_balance"].get(str(seed), {}).get("backend_order")
    if not isinstance(periods, list) or len(periods) != 4 or order not in ("ABBA", "BAAB"):
        raise ValueError("Timing unit requires the four frozen ABBA/BAAB periods")
    for index, period in enumerate(periods):
        if (period.get("index") != index or period.get("backend") != order[index]
                or period.get("replay_bursts") != fixed or period.get("graph_replays") != fixed * 8
                or period.get("reset_calls") != fixed * 8 * 1152 or period.get("norm_calls") != fixed * 8 * 1152
                or not _finite_number(period.get("wall_seconds")) or period["wall_seconds"] <= 0
                or not _finite_number(period.get("cuda_event_seconds")) or period["cuda_event_seconds"] <= 0
                or period.get("validation", {}).get("active_pool_outputs_bit_exact") is not True):
            raise ValueError("Timing period differs from fixed-work order, call counts, or exactness checks")
    telemetry = record.get("telemetry")
    if record.get("performance_collection") is not True or not isinstance(telemetry, dict):
        raise ValueError("Timing result lacks an explicit telemetry observation record")
    if telemetry.get("status") == "recorded":
        if (telemetry.get("interval_seconds") != 1 or type(telemetry.get("sample_count")) is not int
                or telemetry["sample_count"] <= 0 or type(telemetry.get("coverage_complete")) is not bool):
            raise ValueError("Recorded NVML telemetry lacks valid one-second coverage metadata")
        samples = telemetry.get("samples")
        if not isinstance(samples, list) or len(samples) != telemetry["sample_count"]:
            raise ValueError("Recorded NVML samples differ from their count")
        timestamps = []
        for sample in samples:
            if not isinstance(sample, dict) or sample.get("status") not in ("valid", "partial", "error"):
                raise ValueError("NVML sample must preserve its valid/partial/error status")
            for name in ("monotonic_seconds", "scheduled_monotonic_seconds", "query_end_monotonic_seconds"):
                value = sample.get(name)
                if value is not None and not _finite_number(value):
                    raise ValueError("NVML sample clock value must be finite when present")
            if _finite_number(sample.get("monotonic_seconds")):
                timestamps.append(sample["monotonic_seconds"])
            import coverage as query_coverage
            profile=sample.get("sample_profile");query_coverage.validate_profile(sample,profile)
            fields = ("utilization_percent", "power_watts", "temperature_c") + (("memory_used_bytes",) if profile=="full_scalar" else ())
            if sample["status"] == "valid":
                values = [sample.get(name) for name in fields]
                if (any(not _finite_number(value) for value in values)
                        or not 0 <= values[0] <= 100 or values[1] < 0 or values[2] < 0 or values[3] < 0):
                    raise ValueError("Valid NVML sample lacks finite in-range resource readings")
        if timestamps != sorted(timestamps) or (telemetry["coverage_complete"]
                                                and any(sample["status"] != "valid" for sample in samples)):
            raise ValueError("NVML sample time order or complete-coverage claim is inconsistent")
    elif telemetry.get("status") == "unavailable":
        if not isinstance(telemetry.get("reason"), str) or not telemetry["reason"]:
            raise ValueError("Unavailable NVML telemetry must preserve its reason")
    else:
        raise ValueError("Timing telemetry status must explicitly be recorded or unavailable")


def prepare(plan: dict, args, *, root: Path = ROOT) -> PreparedPipeline:
    """CPU-only gates. Expected args: source_pin, pipeline_pin, build_manifest,
    extension, upstream_source, ablation_summary, matched_audit and timing_pin.
    `source_pin` is the four-physical qualification pin; `pipeline_pin` is this
    study's controller pin. The upstream source is a directory, not a file.
    """
    require_registered(plan)
    verify_positive_prerequisite(plan,root=root)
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
                                 "ablation_proof": dict(proof.identity)}))
    capability_scope = 'sampler_native' if args.mode == 'sampler-native' else 'gpu'
    if args.mode == 'sampler-native':
        if args.seed != 8100 or args.pool is not None or args.timing_pin is not None:
            raise ValueError('Native sampler qualification uses8100/no pool/no timing pin')
        timing_hash = None
    elif args.mode == "pilot":
        if args.seed != 8100 or args.pool is not None or args.timing_pin is not None:
            raise ValueError("Pilot mode requires seed 8100, no pool, and no timing pin")
        timing_hash = None
    elif args.mode == "timing":
        if args.seed not in plan["timing"]["heldout_seeds"] or args.pool not in plan["tensor"]["pool_sizes"]:
            raise ValueError("Timing mode requires a registered held-out seed and pool")
        timing = validate_timing_pin(plan, Path(args.timing_pin), eligibility_sha256=eligibility, root=root)
        if timing["pin"].get("pilot_public_proof") != {
                "capability_scope": "gpu", "plan_sha256": sha(canonical(plan)), "eligibility_sha256": eligibility,
                "pipeline_pin_sha256": sha(pipeline_pin.read_bytes()),
                "ablation_pin_sha256": sha(ablation_pin_bytes), "manifest_sha256": sha(manifest_bytes),
                "extension_sha256": sha(extension_bytes), "source_identity": sources,
                "manifest": build["manifest"], "timing_pin_sha256": None}:
            raise ValueError("Published pilot was prepared from different scientific inputs")
        timing_hash = timing["sha256"]
    else:
        raise ValueError("Unknown pipeline mode")
    if capability_scope == 'gpu':
        validate_native_sampler_proof(plan, root=root)
    return PreparedPipeline(
        plan_sha256=sha(canonical(plan)), eligibility_sha256=eligibility,
        pipeline_pin_sha256=sha(pipeline_pin.read_bytes()), ablation_pin_sha256=sha(ablation_pin_bytes),
        manifest_sha256=sha(manifest_bytes), extension_sha256=sha(extension_bytes),
        source_identity=sources, manifest=build["manifest"], prior_controller=prior_controller,
        timing_pin_sha256=timing_hash, capability_scope=capability_scope, _seal=_SEAL)


def require_prepared(prepared: PreparedPipeline, plan: dict) -> dict:
    if (not isinstance(prepared, PreparedPipeline) or prepared._seal is not _SEAL
            or prepared.plan_sha256 != sha(canonical(plan))):
        raise ValueError("Only this process's verified protocol capability may enter runtime")
    return {"capability_scope": prepared.capability_scope, "plan_sha256": prepared.plan_sha256, "eligibility_sha256": prepared.eligibility_sha256,
            "pipeline_pin_sha256": prepared.pipeline_pin_sha256, "ablation_pin_sha256": prepared.ablation_pin_sha256,
            "manifest_sha256": prepared.manifest_sha256, "extension_sha256": prepared.extension_sha256,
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


def require_gpu_prepared(prepared, plan):
    identity = require_prepared(prepared, plan)
    if identity.get('capability_scope') != 'gpu':
        raise ValueError('Sampler-native source capability cannot enter CUDA runtime')
    return identity


def validate_native_sampler_proof(plan, *, root=ROOT):
    import native_proof
    return native_proof.check(plan,root,CONTROL_NAMES,published=lambda revision,name:_git_blob(root,revision,name))
