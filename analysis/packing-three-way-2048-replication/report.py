"""Reconstruct the registered three-backend cohort from retained raw records."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/packing-three-way-2048-replication"))
import design
import protocol


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_publishable(path):
    return path.is_file() and path.suffix != ".pyc" and "__pycache__" not in path.parts


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


NVML_FIELDS = (
    "study_id", "seed", "pool", "backend", "period_index", "sample_index",
    "period_coverage_complete", "sample_status", "monotonic_seconds", "unix_time_seconds",
    "scheduled_monotonic_seconds", "query_end_monotonic_seconds", "utilization_percent",
    "memory_utilization_percent", "memory_used_bytes", "memory_free_bytes", "memory_total_bytes",
    "power_watts", "temperature_c", "sm_clock_mhz", "function_statuses_json", "errors_json",
    "raw_sample_json",
)


def display_metric(value, digits, unit=""):
    return "unavailable" if value is None else ("%.*f%s" % (digits, value, unit))


def require_counts(value, label):
    fields = ("normalized_mismatches", "residual_mismatches", "tail_mismatches", "guard_mismatches")
    if not isinstance(value, dict) or any(type(value.get(name)) is not int or value[name] != 0 for name in fields):
        raise ValueError(label + " is not an exact bitwise pass")


def validate_backend_checks(checks, label, pool):
    if not isinstance(checks, dict) or set(checks) != set(protocol.BACKENDS):
        raise ValueError(label + " lacks all three backend validations")
    for backend, result in checks.items():
        if not isinstance(result, dict) or set(result) != {"full", "prefix", "active_prefix_reset_verified"}:
            raise ValueError(label + " malformed backend proof: " + backend)
        if result["active_prefix_reset_verified"] is not True:
            raise ValueError(label + " did not verify the active prefix reset")
        for scope in ("full", "prefix"):
            require_counts(result[scope], label + " " + backend + " " + scope)
            active_rows = 2048 if scope == "full" else 512
            if (result[scope].get("full_rows_compared") != 2048
                    or result[scope].get("active_rows_compared") != active_rows
                    or result[scope].get("tail_rows_compared") != 2048-active_rows
                    or result[scope].get("guard_rows_per_output_checked") != 1
                    or result[scope].get("guard_output_buffers_checked") != 4
                    or result[scope].get("guard_slots_checked") != max(protocol.POOLS)
                    or result[scope].get("guard_pattern_bf16_bits") != "3f80"):
                raise ValueError(label + " full-row or tail coverage differs")


def expected_jobs(plan):
    for seed in plan["timing"]["seeds"]:
        for pool in plan["timing"]["orders"][str(seed)]["pool_order"]:
            yield seed, pool


def load_records(plan):
    base = ROOT / "results/packing-three-way-2048-replication/timing/records"
    expected_timing_pin = sha((ROOT / "results/packing-three-way-2048-replication/TIMING_PIN.json").read_bytes())
    records, record_hashes = {}, {}
    for seed, pool in expected_jobs(plan):
        name = "timing-p%d-s%d.json" % (pool, seed)
        path = base / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing registered timing record: " + name)
        raw = path.read_bytes()
        record = json.loads(raw)
        if (record.get("study_id") != plan["study_id"] or record.get("mode") != "timing"
                or record.get("seed") != seed or record.get("pool") != pool
                or record.get("status") != "measured" or record.get("gate_passed") is not True
                or record.get("supervisor_closed") is not True or record.get("supervisor_returncode") != 0
                or record.get("plan_sha256") != sha(canonical(plan))
                or record.get("source_pin_sha256") != plan["registration"]["three_way_source_pin"]["sha256"]
                or record.get("timing_pin_sha256") != expected_timing_pin
                or record.get("public_proof", {}).get("parent_summary_sha256") != plan["registration"]["preceding_current_c"]["sha256"]
                or record.get("public_proof", {}).get("selection_evidence_sha256") != plan["selection_evidence"][0]["sha256"]
                or len(record.get("periods", [])) != 6):
            raise ValueError("Timing record is not the closed registered six-period unit: " + name)
        artifact_dir = base / "artifacts" / name.removesuffix(".json")
        artifacts = record.get("compiled_artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            raise ValueError("Timing record lacks compiled artifacts")
        for artifact, descriptor in artifacts.items():
            if Path(artifact).name != artifact or "\\" in artifact:
                raise ValueError("Unsafe compiled artifact name")
            path = artifact_dir / artifact
            if path.is_symlink() or not path.is_file() or sha(path.read_bytes()) != descriptor.get("sha256"):
                raise ValueError("Retained compiled artifact differs from its unit record: " + artifact)
        key = (seed, pool)
        records[key] = record
        record_hashes[name] = sha(raw)
    if len(records) != 54:
        raise ValueError("Exactly 54 matched input/pool units are required")
    return records, record_hashes


def reconstruct(plan, records):
    rows, memory = [], {}
    nvml = []
    minimum_free = None
    for (seed, pool), record in sorted(records.items()):
        periods = record["periods"]
        order = plan["timing"]["orders"][str(seed)]["backends_by_pool"][str(pool)]
        if [period.get("backend") for period in periods] != order:
            raise ValueError("Observed backend order differs from the registered seed/pool sequence")
        exact, headroom, telemetry_ok = True, True, True
        for index, period in enumerate(periods):
            if (period.get("index") != index or period.get("seed") != seed or period.get("pool") != pool
                    or period.get("measured_output_checked_before_mutation") is not True):
                raise ValueError("Period index, matched input, pool or overwrite-order proof differs")
            require_counts(period.get("measured_output"), "Measured output before validation replay")
            validate_backend_checks(period.get("pre_validation", {}).get("backend_checks"), "pre-period validation", pool)
            validate_backend_checks(period.get("validation", {}).get("backend_checks"), "post-period validation", pool)
            resources = period.get("resources")
            if not isinstance(resources, dict) or set(resources) != {"before_measurement", "after_validation"}:
                raise ValueError("Per-period headroom observations are incomplete")
            for scope, snapshot in resources.items():
                free = snapshot.get("free_bytes") if isinstance(snapshot, dict) else None
                if type(free) is not int:
                    raise ValueError("Per-period free-memory observation is absent")
                minimum_free = free if minimum_free is None else min(minimum_free, free)
                if free < protocol.MINIMUM_FREE_BYTES:
                    headroom = False
            telemetry = period.get("telemetry")
            coverage = protocol.telemetry_complete(
                telemetry, period.get("period_start_monotonic_seconds"), period.get("period_end_monotonic_seconds"))
            telemetry_ok = telemetry_ok and coverage
            if isinstance(telemetry, dict) and isinstance(telemetry.get("samples"), list):
                nvml.extend(telemetry["samples"])
            exact = exact and all(period["measured_output"][name] == 0 for name in
                                  ("normalized_mismatches", "residual_mismatches", "tail_mismatches", "guard_mismatches"))
            rows.append(dict(seed=seed, pool=pool, backend=period["backend"], period_index=index,
                             work_count=period["norm_calls"], wall_seconds=period["wall_seconds"],
                             cuda_seconds=period["cuda_event_seconds"],
                             exact=all(period["measured_output"][name] == 0 for name in
                                       ("normalized_mismatches", "residual_mismatches", "tail_mismatches", "guard_mismatches")),
                             headroom_before_bytes=resources["before_measurement"]["free_bytes"],
                             headroom_after_bytes=resources["after_validation"]["free_bytes"],
                             telemetry_coverage_complete=coverage,
                             nvml_samples=telemetry.get("sample_count", 0) if isinstance(telemetry, dict) else 0))
        memory[seed, pool] = dict(exact=bool(exact), headroom=bool(headroom),
                                  full_memory_coverage=bool(telemetry_ok))
    if len(rows) != 324:
        raise ValueError("Exactly 324 accepted measured periods are required")
    ratios = protocol.summarize_rates(rows)
    by_pool = {}
    for pool in protocol.POOLS:
        matched = {seed: ratios[pool][seed] for seed in plan["timing"]["seeds"]}
        full = {seed: memory[seed, pool] for seed in plan["timing"]["seeds"]}
        by_pool[str(pool)] = dict(
            per_seed=matched,
            decisions=protocol.pool_decisions(matched, full),
            full_memory_by_seed={str(seed): full[seed] for seed in plan["timing"]["seeds"]})
    valid = [sample for sample in nvml
             if isinstance(sample, dict) and sample.get("status") == "valid"]
    resource = {}
    for field in ("utilization_percent", "memory_used_bytes", "power_watts", "temperature_c", "sm_clock_mhz"):
        values = [sample[field] for sample in valid if type(sample.get(field)) in (int, float)
                  and math.isfinite(sample[field])]
        resource[field] = dict(valid_n=len(values), median=statistics.median(values) if values else None,
                               maximum=max(values) if values else None)
    resource.update(total_samples=len(nvml), valid_samples=len(valid), incomplete_samples=len(nvml)-len(valid),
                    telemetry_complete_periods=sum(row["telemetry_coverage_complete"] for row in rows),
                    telemetry_periods=len(rows),
                    coverage_fraction=(len(valid)/len(nvml) if nvml else 0.0),
                    minimum_observed_free_bytes=minimum_free,
                    scope="One-second in-period NVML snapshots; not hardware counters or an energy measurement")
    return rows, by_pool, resource


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    if fieldnames is None:
        if not rows:
            raise ValueError("CSV field names are required when the dataset has no rows")
        fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs():
    plan = design.load()
    design.require_executable(plan)
    records, record_hashes = load_records(plan)
    periods, by_pool, resource = reconstruct(plan, records)
    destination = ROOT / "results/packing-three-way-2048-replication"
    primary = []
    for pool, summary in by_pool.items():
        for seed, item in summary["per_seed"].items():
            for backend, rates in item["rates"].items():
                row = dict(pool=pool, seed=seed, backend=backend,
                           wall_calls_per_second=rates["wall"], cuda_calls_per_second=rates["cuda"],
                           four_vs_backend_wall_ratio=None, four_vs_backend_cuda_ratio=None)
                if backend in ("two_physical", "qualified_cpp"):
                    row["four_vs_backend_wall_ratio"] = item["ratios"][backend]["wall"]
                    row["four_vs_backend_cuda_ratio"] = item["ratios"][backend]["cuda"]
                primary.append(row)
    timing_sha = sha((destination / "TIMING_PIN.json").read_bytes())
    pin_sha = plan["registration"]["three_way_source_pin"]["sha256"]
    parent_sha = plan["registration"]["preceding_current_c"]["sha256"]
    summary = {
        "schema_version": 1, "study_id": plan["study_id"], "registered": True,
        "dataset_state": "complete", "timing_state": "complete",
        "active_rows": plan["workload"]["rows"],
        "persistent_output_bytes": plan["workload"]["persistent_output_bytes"],
        "guard_rows_per_output": plan["workload"]["guard_rows_per_output"],
        "registered_timing_units": 54, "successful_timing_units": len(records),
        "registered_periods": 324, "observed_admitted_periods": len(periods),
        "performance_collection": True,
        "source_pin_sha256": pin_sha, "preceding_current_c_summary_sha256": parent_sha,
        "selection_evidence_summary_sha256": plan["selection_evidence"][0]["sha256"],
        "timing_pin_sha256": timing_sha,
        "unit_record_sha256": dict(sorted(record_hashes.items())),
        "periods_by_pool": by_pool, "gpu_resource_usage": resource,
        "minimum_free_memory_bytes_across_period_boundaries": resource["minimum_observed_free_bytes"],
        "interpretation": {
            "primary": "Descriptive matched ratios across 18 fresh inputs for each pool, with two technical periods per implementation.",
            "threshold": "The four/two and four/C++ performance components are decided independently; all 18 fresh inputs must reach 1.05 on both clocks.",
            "limits": ["single H100", "fixed software and binary identities", "synthetic reset plus RMSNorm workload",
                       "no population confidence intervals", "no energy or serving-default claim",
                       "graph addresses and topology checked, opaque kernel arguments not introspected"]
        }
    }
    write_csv(destination / "periods.csv", periods)
    write_csv(destination / "primary.csv", primary)
    nvml_samples = []
    for (seed, pool), record in sorted(records.items()):
        for period in record["periods"]:
            telemetry = period.get("telemetry")
            if not isinstance(telemetry, dict):
                telemetry = {}
            coverage_complete = protocol.telemetry_complete(
                telemetry, period["period_start_monotonic_seconds"], period["period_end_monotonic_seconds"])
            samples = telemetry.get("samples")
            if not isinstance(samples, list):
                samples = []
            for sample_index, sample in enumerate(samples):
                if not isinstance(sample, dict):
                    sample = {"status": "malformed", "raw_value": sample}
                nvml_samples.append(dict(
                    study_id=plan["study_id"], seed=seed, pool=pool, backend=period["backend"],
                    period_index=period["index"], sample_index=sample_index,
                    period_coverage_complete=coverage_complete,
                    sample_status=sample.get("status"),
                    monotonic_seconds=sample.get("monotonic_seconds"),
                    unix_time_seconds=sample.get("unix_time_seconds"),
                    scheduled_monotonic_seconds=sample.get("scheduled_monotonic_seconds"),
                    query_end_monotonic_seconds=sample.get("query_end_monotonic_seconds"),
                    utilization_percent=sample.get("utilization_percent"),
                    memory_utilization_percent=sample.get("memory_utilization_percent"),
                    memory_used_bytes=sample.get("memory_used_bytes"),
                    memory_free_bytes=sample.get("memory_free_bytes"),
                    memory_total_bytes=sample.get("memory_total_bytes"),
                    power_watts=sample.get("power_watts"), temperature_c=sample.get("temperature_c"),
                    sm_clock_mhz=sample.get("sm_clock_mhz"),
                    function_statuses_json=canonical(sample.get("function_statuses", {})).decode(),
                    errors_json=canonical(sample.get("errors", {})).decode(),
                    raw_sample_json=canonical(sample).decode()))
    write_csv(destination / "nvml_samples.csv", nvml_samples, fieldnames=NVML_FIELDS)
    summary["analysis_controller_sha256"] = {
        "report.py": sha(Path(__file__).read_bytes()),
        "protocol.py": sha((ROOT / "experiments/packing-three-way-2048-replication/protocol.py").read_bytes()),
        "design.py": sha((ROOT / "experiments/packing-three-way-2048-replication/design.py").read_bytes()),
    }
    summary["inputs_sha256"] = {
        path.relative_to(destination).as_posix(): sha(path.read_bytes())
        for path in sorted(destination.rglob("*"))
        if is_publishable(path) and path.name not in {"summary.json", "REPORT.md", "SHA256SUMS"}
    }
    (destination / "summary.json").write_bytes(canonical(summary) + b"\n")
    report = [
        "# Same-output three-backend RMSNorm comparison at 2048 active rows", "",
        "Dataset state: complete (54 matched input/pool units, 324 measured periods; 18 fresh seeds).", "",
        "Each input/pool runs the qualified C++ operator and both original Triton implementations on one shared timed output pair. The separate C++ reference pair supports exact full-output checks; a sentinel row after every output slot checks the end boundary.", "",
        "## Performance decisions", "",
        "The four/two and four/C++ decisions use separate denominators. A pass requires all 18 fresh matched inputs to reach a 1.05 throughput ratio on both wall and CUDA-event clocks. The full-memory gate is reported separately.", "",
    ]
    for pool in protocol.POOLS:
        decisions = by_pool[str(pool)]["decisions"]
        report.extend(["### Pool %d" % pool, "",
                       "- Four vs two performance component: **%s**" % ("pass" if decisions["four_vs_two_performance_component"] else "fail"),
                       "- Four vs C++ performance component: **%s**" % ("pass" if decisions["four_vs_cpp_performance_component"] else "fail"),
                       "- Component disagreement: **%s**" % decisions["component_disagreement"],
                       "- Full-memory coverage complete: **%s**" % decisions["full_memory_coverage_complete"],
                       "- Four vs two full-memory composite eligible: **%s**" % decisions["four_vs_two_full_memory_composite_eligible"],
                       "- Four vs C++ full-memory composite eligible: **%s**" % decisions["four_vs_cpp_full_memory_composite_eligible"], ""])
    coverage_pools = [str(pool) for pool in protocol.POOLS
                      if by_pool[str(pool)]["decisions"]["full_memory_coverage_complete"]]
    coverage_text = ", ".join(coverage_pools) if coverage_pools else "none"
    four_two_pools = [str(pool) for pool in protocol.POOLS
                      if by_pool[str(pool)]["decisions"]["four_vs_two_full_memory_composite_eligible"]]
    four_cpp_pools = [str(pool) for pool in protocol.POOLS
                      if by_pool[str(pool)]["decisions"]["four_vs_cpp_full_memory_composite_eligible"]]
    four_two_text = ", ".join(four_two_pools) if four_two_pools else "none"
    four_cpp_text = ", ".join(four_cpp_pools) if four_cpp_pools else "none"
    peak_memory = resource["memory_used_bytes"]["maximum"]
    report.extend(["## H100 observations", "",
                   "Valid NVML observations: %d / %d; %d / %d periods meet the registered full-window coverage rule; median GPU utilization %s; median power %s; maximum sampled power %s; peak sampled memory %s." % (
                       resource["valid_samples"], resource["total_samples"],
                       resource["telemetry_complete_periods"], resource["telemetry_periods"],
                       display_metric(resource["utilization_percent"]["median"], 1, "%"),
                       display_metric(resource["power_watts"]["median"], 3, " W"),
                       display_metric(resource["power_watts"]["maximum"], 3, " W"),
                       display_metric(peak_memory / (1 << 30) if peak_memory is not None else None, 3, " GiB")),
                   "Complete full-window NVML coverage was observed for pools: %s. The full-memory composite was eligible for pools %s (four vs two) and %s (four vs C++)." % (
                       coverage_text, four_two_text, four_cpp_text), "",
                   "These are sampled device snapshots, not energy measurement or hardware-counter evidence.", "",
                   "## Reproduction limits", "",
                   "This is a descriptive 18-input independent replication on one H100 and one pinned software/build stack. Two periods per backend are technical repeats. The results do not establish a universal row threshold, a serving default, or an isolated warp/register/cache mechanism.", "",
                   "Raw unit records and PTX/cubin artifacts are retained beside the summary. See `periods.csv`, `primary.csv`, `nvml_samples.csv`, `TIMING_PIN.json`, and `SOURCE_PIN.json`.", ""])
    (destination / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    checksums = []
    for path in sorted(destination.rglob("*")):
        if is_publishable(path) and path.name != "SHA256SUMS":
            checksums.append((path.relative_to(destination).as_posix(), sha(path.read_bytes())))
    (destination / "SHA256SUMS").write_text(
        "".join(digest + "  " + name + "\n" for name, digest in checksums), encoding="utf-8")
    return dict(dataset_state="complete", units=len(records), periods=len(rows),
                summary_sha256=sha((destination / "summary.json").read_bytes()),
                report_sha256=sha((destination / "REPORT.md").read_bytes()),
                resource_usage=resource)


if __name__ == "__main__":
    print(json.dumps(write_outputs(), indent=2))
