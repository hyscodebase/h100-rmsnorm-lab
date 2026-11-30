"""Reconstruct paired event-wait outcomes from source-pinned H100 evidence."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import statistics
import sys

import campaign as c
import recover as local_recovery
from sustained_sensors import FIELDS as SENSOR_FIELDS

r = c.original
SPLIT, FUSED = r.d.chain.SPLIT, r.d.chain.FUSED
BACKENDS = (("split", SPLIT), ("fused", FUSED))
STAGE_FIELDS = (
    "prefix_seconds", "begin_record_seconds", "enqueue_seconds", "end_record_seconds",
    "synchronize_seconds", "elapsed_query_seconds", "suffix_seconds", "call_wall_seconds",
    "thread_cpu_seconds", "process_cpu_seconds", "unclassified_wall_minus_thread_cpu_seconds",
)


def stamp(value):
    return datetime.fromisoformat(value).timestamp()


def median(values):
    return statistics.median(values) if values else None


def closing_receipt(path, record):
    entries = [r.read(p) for p in (r.RAW / "attempts").glob(path.stem + "-*.json")]
    digest = r.ev.sha(path.read_bytes())
    closed = [
        item for item in entries
        if item.get("status") == "closed"
        and item.get("record_sha256") == digest
        and item.get("producing_attempt") == record["attempt"]
    ]
    producers = [
        item for item in entries
        if item.get("attempt") == record["attempt"] and not item.get("cache_only")
    ]
    if len(closed) != 1 or len(producers) != 1:
        raise ValueError("Missing unique producing/closing receipt for " + path.stem)
    if closed[0].get("origin") == "local_validation_recovery":
        local_recovery.validate_recovery_receipt(closed[0], record, path.read_bytes())
    return digest, closed[0]


def trace_rows(key, policy, rows, width, seed, result):
    diagnostic = result["diagnostics"]
    if diagnostic["mode"] != "instrumented":
        raise ValueError("Both policies require the recorded instrumentation")
    timing = result["timing"]
    windows = diagnostic["windows"]
    if timing is None:
        if windows:
            raise ValueError("Qualification contains timed traces")
        return [], []
    if len(windows) != 8:
        raise ValueError("Four warmups and four measured windows are required")
    output, window_rows = [], []
    tick_names = (
        "call_start_ns", "body_start_ns", "after_begin_ns", "after_enqueue_ns",
        "after_end_record_ns", "after_sync_ns", "after_elapsed_ns", "call_end_ns",
    )
    for index, window in enumerate(windows):
        kind = "warmup" if index % 2 == 0 else "measured"
        block = timing["blocks"][index // 2]
        expected = block["warmup"] if kind == "warmup" else block
        if window["sequence"] != index or window["kind"] != kind:
            raise ValueError("Diagnostic window order differs")
        if len(window["trace"]) != len(expected["bursts"]):
            raise ValueError("Trace does not cover the measured burst sequence")
        if any(window[name] != expected[name] for name in ("wall_seconds", "cuda_ms", "normalized_rows")):
            raise ValueError("Diagnostic window differs from scientific timing")
        if not math.isclose(sum(t["cuda_ms"] for t in window["trace"]), window["cuda_ms"], abs_tol=1e-6):
            raise ValueError("Traced CUDA durations differ")
        window_rows.append(dict(
            key=key, policy=policy, rows=rows, width=width, seed=seed,
            sequence=index, kind=kind, backend=block["backend"],
            round=block["round"], position=block["position"],
            wall_seconds=window["wall_seconds"], cuda_seconds=window["cuda_ms"] / 1000,
            normalized_rows=window["normalized_rows"], trace_calls=len(window["trace"]),
            cgroup_before=json.dumps(window["cgroup_before"], sort_keys=True),
            cgroup_after=json.dumps(window["cgroup_after"], sort_keys=True),
        ))
        for call_index, (call, burst) in enumerate(zip(window["trace"], expected["bursts"], strict=True)):
            ticks = [call[name] for name in tick_names]
            if any(not isinstance(t, int) for t in ticks) or ticks != sorted(ticks):
                raise ValueError("Invalid host-stage timestamps")
            start = ticks[0] / 1e9 - window["origin_perf_counter_s"]
            end = ticks[-1] / 1e9 - window["origin_perf_counter_s"]
            if start < burst["start_s"] - 1e-6 or end > burst["end_s"] + 1e-6:
                raise ValueError("Host trace lies outside its scientific burst")
            if call["cuda_ms"] != burst["cuda_ms"] or call["repeats"] != r.d.chain.base.BURST_REPLAYS:
                raise ValueError("Burst event duration or work differs")
            deltas = [right - left for left, right in zip(ticks, ticks[1:])]
            wall_ns = ticks[-1] - ticks[0]
            if sum(deltas) != wall_ns:
                raise ValueError("Stage partition does not reconstruct its call")
            usage = call["rusage"]
            if call["thread_cpu_ns"] < 0 or call["process_cpu_ns"] < 0 or any(v < 0 for v in usage.values()):
                raise ValueError("Negative CPU or resource-counter difference")
            output.append(dict(
                key=key, policy=policy, rows=rows, width=width, seed=seed,
                window=index, kind=kind, backend=block["backend"], round=block["round"],
                position=block["position"], call=call_index,
                call_start_ns=ticks[0], call_end_ns=ticks[-1], cuda_seconds=call["cuda_ms"] / 1000,
                call_wall_seconds=wall_ns / 1e9,
                prefix_seconds=deltas[0] / 1e9, begin_record_seconds=deltas[1] / 1e9,
                enqueue_seconds=deltas[2] / 1e9, end_record_seconds=deltas[3] / 1e9,
                synchronize_seconds=deltas[4] / 1e9, elapsed_query_seconds=deltas[5] / 1e9,
                suffix_seconds=deltas[6] / 1e9,
                thread_cpu_seconds=call["thread_cpu_ns"] / 1e9,
                process_cpu_seconds=call["process_cpu_ns"] / 1e9,
                unclassified_wall_minus_thread_cpu_seconds=(wall_ns - call["thread_cpu_ns"]) / 1e9,
                **usage,
            ))
    return output, window_rows


def backend_rates(key, policy, rows, width, seed, timing, traces):
    output = []
    measured = [t for t in traces if t["kind"] == "measured"]
    for label, backend in BACKENDS:
        blocks = [b for b in timing["blocks"] if b["backend"] == backend]
        if len(blocks) != 2:
            raise ValueError("A backend requires its two complete measured periods")
        calls = [t for t in measured if t["backend"] == backend]
        if len(calls) != sum(len(b["bursts"]) for b in blocks):
            raise ValueError("CPU accounting does not cover all measured backend bursts")
        normalized_rows = sum(b["normalized_rows"] for b in blocks)
        thread_cpu = sum(t["thread_cpu_seconds"] for t in calls)
        process_cpu = sum(t["process_cpu_seconds"] for t in calls)
        output.append(dict(
            key=key, policy=policy, rows=rows, width=width, seed=seed,
            backend=backend, backend_label=label, normalized_rows=normalized_rows,
            measured_calls=len(calls), thread_cpu_seconds=thread_cpu,
            process_cpu_seconds=process_cpu, thread_cpu_seconds_per_row=thread_cpu / normalized_rows,
            process_cpu_seconds_per_row=process_cpu / normalized_rows,
            wall_rows_s=timing["median_rows_per_second"][backend],
            cuda_rows_s=median([b["normalized_rows"] / (b["cuda_ms"] / 1000) for b in blocks]),
            wall_seconds=sum(b["wall_seconds"] for b in blocks),
            cuda_seconds=sum(b["cuda_ms"] / 1000 for b in blocks),
        ))
    return output


def order_rates(key, policy, rows, width, seed, timing, traces):
    output = []
    for turn, sequence in enumerate(timing["order"]):
        blocks = {b["backend"]: b for b in timing["blocks"] if b["round"] == turn}
        if set(blocks) != {SPLIT, FUSED}:
            raise ValueError("A backend order is incomplete")
        item = dict(key=key, policy=policy, rows=rows, width=width, seed=seed,
                    round=turn, first=sequence[0], second=sequence[1])
        for label, backend in BACKENDS:
            block = blocks[backend]
            cpu = sum(t["thread_cpu_seconds"] for t in traces
                      if t["kind"] == "measured" and t["round"] == turn and t["backend"] == backend)
            item[label + "_rows_s"] = block["normalized_rows"] / block["wall_seconds"]
            item[label + "_cuda_rows_s"] = block["normalized_rows"] / (block["cuda_ms"] / 1000)
            item[label + "_thread_cpu_seconds_per_row"] = cpu / block["normalized_rows"]
        item["wall_gain_pct"] = 100 * (item["fused_rows_s"] / item["split_rows_s"] - 1)
        item["cuda_gain_pct"] = 100 * (item["fused_cuda_rows_s"] / item["split_cuda_rows_s"] - 1)
        output.append(item)
    return output


def primary_outcomes(backend_rows):
    indexed = {(v["rows"], v["width"], v["seed"], v["backend"], v["policy"]): v for v in backend_rows}
    output = []
    for rows, width in c.PLAN["shapes"]:
        for seed in c.PLAN["timing_seeds"]:
            for label, backend in BACKENDS:
                spin = indexed.get((rows, width, seed, backend, "spin"))
                blocking = indexed.get((rows, width, seed, backend, "blocking"))
                item = dict(rows=rows, width=width, seed=seed, backend=backend, backend_label=label,
                            complete_policy_pair=spin is not None and blocking is not None)
                for policy, values in (("spin", spin), ("blocking", blocking)):
                    if values is not None:
                        for name in ("thread_cpu_seconds_per_row", "thread_cpu_seconds", "normalized_rows",
                                     "cuda_rows_s", "wall_rows_s"):
                            item[policy + "_" + name] = values[name]
                        item.update({
                            policy + "_" + name: values[name]
                            for name in ("started_utc", "finished_utc", "campaign_revision") if name in values
                        })
                if item["complete_policy_pair"]:
                    reference_cpu = spin["thread_cpu_seconds_per_row"]
                    ratio = blocking["thread_cpu_seconds_per_row"] / reference_cpu if reference_cpu else None
                    event_ratio = blocking["cuda_rows_s"] / spin["cuda_rows_s"]
                    item.update(
                        cpu_per_row_ratio=ratio, cuda_rate_ratio=event_ratio,
                        wall_rate_ratio=blocking["wall_rows_s"] / spin["wall_rows_s"],
                        policy_start_gap_seconds=abs((datetime.fromisoformat(blocking["started_utc"])
                                                      - datetime.fromisoformat(spin["started_utc"])).total_seconds())
                        if spin.get("started_utc") and blocking.get("started_utc") else None,
                        evaluable=ratio is not None,
                        cpu_criterion_passed=ratio <= c.PLAN["cpu_per_row_ratio_ceiling"] if ratio is not None else None,
                        cuda_criterion_passed=event_ratio >= c.PLAN["cuda_rate_ratio_floor"],
                    )
                    item["operational_screen_passed"] = (
                        item["cpu_criterion_passed"] and item["cuda_criterion_passed"]
                        if item["evaluable"] else None
                    )
                output.append(item)
    summaries = []
    expected = len(c.PLAN["timing_seeds"])
    for rows, width in c.PLAN["shapes"]:
        backend_summary = []
        for label, backend in BACKENDS:
            group = [v for v in output if (v["rows"], v["width"], v["backend"]) == (rows, width, backend)]
            complete = [v for v in group if v["complete_policy_pair"]]
            evaluable = [v for v in complete if v["evaluable"]]
            if len(complete) < expected:
                outcome = "pending"
            elif len(evaluable) < expected:
                outcome = "not evaluable"
            else:
                outcome = "passes" if all(v["operational_screen_passed"] for v in evaluable) else "does not pass"
            backend_summary.append(dict(
                backend=backend, backend_label=label, complete_seed_pairs=len(complete),
                evaluable_seed_pairs=len(evaluable), expected_seed_pairs=expected,
                cpu_passes=sum(bool(v.get("cpu_criterion_passed")) for v in complete),
                cuda_passes=sum(bool(v.get("cuda_criterion_passed")) for v in complete),
                joint_passes=sum(bool(v.get("operational_screen_passed")) for v in complete),
                median_cpu_per_row_ratio=median([v["cpu_per_row_ratio"] for v in evaluable]),
                median_cuda_rate_ratio=median([v["cuda_rate_ratio"] for v in complete]),
                outcome=outcome,
            ))
        outcomes = [v["outcome"] for v in backend_summary]
        outcome = ("pending" if "pending" in outcomes else "not evaluable" if "not evaluable" in outcomes
                   else "passes" if all(v == "passes" for v in outcomes) else "does not pass")
        summaries.append(dict(rows=rows, width=width, outcome=outcome, backends=backend_summary))
    return output, summaries


def fingerprint_set(result):
    values = result["numerical"]["source_fingerprints"]
    return {values["weight_sha256"], *values["projection_weight_sha256"],
            *(value for pair in values["stream_input_sha256"] for value in pair)}


def audit():
    revision, controller, historical_revision, manifest, _ = c.campaign_sources()
    expected = list(c.jobs())
    keys = [c.key(*job) for job in expected]
    tables = {name: [] for name in TABLE_FIELDS}
    fingerprints = {}
    period_results = {}
    scheduled = sampled = missed = 0
    for path in sorted((r.RAW / "records").glob("*.json")):
        if path.stem not in keys:
            raise ValueError("Unregistered checkpoint " + path.stem)
        policy, rows, width, seed = expected[keys.index(path.stem)]
        c.select_mode(policy)
        record = r.read(path)
        c.validate(rows, width, seed, record, r.qualification_bytes(rows, width, seed))
        digest, close = closing_receipt(path, record)
        tables["units.csv"].append(dict(
            key=path.stem, policy=policy, rows=rows, width=width, seed=seed,
            status=record["status"], started_utc=record["started_utc"], finished_utc=record["finished_utc"],
            sha256=digest, compute_processes_before=record.get("before", {}).get("compute_processes"),
            compute_processes_after=record.get("after", {}).get("compute_processes"),
            campaign_revision=record["campaign_revision"],
            controller_manifest_sha256=record["controller_manifest_sha256"],
            closing_origin=close.get("origin"),
            local_validator_revision=close.get("local_recovery", {}).get("validator_campaign_revision"),
        ))
        if record["status"] != "measured":
            continue
        result = record["result"]
        identity = (rows, width, seed)
        fp = result["numerical"]["source_fingerprints"]
        if identity in fingerprints and fingerprints[identity][0] != fp:
            raise ValueError("Paired policies use different immutable inputs")
        fingerprints[identity] = (fp, fingerprint_set(result))
        for index, request in enumerate(result["event_wait"]["end_event_requests"]):
            tables["event-requests.csv"].append(dict(
                key=path.stem, policy=policy, rows=rows, width=width, seed=seed,
                request=index, **request,
            ))
        traces, windows = trace_rows(path.stem, policy, rows, width, seed, result)
        tables["traces.csv"].extend(traces)
        tables["windows.csv"].extend(windows)
        timing = result["timing"]
        if timing:
            backend = backend_rates(path.stem, policy, rows, width, seed, timing, traces)
            for values in backend:
                values.update(
                    started_utc=record["started_utc"], finished_utc=record["finished_utc"],
                    campaign_revision=record["campaign_revision"],
                )
            tables["backend-rates.csv"].extend(backend)
            values = {v["backend_label"]: v for v in backend}
            tables["cases.csv"].append(dict(
                key=path.stem, policy=policy, rows=rows, width=width, seed=seed,
                split_rows_s=values["split"]["wall_rows_s"], fused_rows_s=values["fused"]["wall_rows_s"],
                wall_gain_pct=100 * (values["fused"]["wall_rows_s"] / values["split"]["wall_rows_s"] - 1),
                split_cuda_rows_s=values["split"]["cuda_rows_s"], fused_cuda_rows_s=values["fused"]["cuda_rows_s"],
                cuda_gain_pct=100 * (values["fused"]["cuda_rows_s"] / values["split"]["cuda_rows_s"] - 1),
            ))
            tables["orders.csv"].extend(order_rates(path.stem, policy, rows, width, seed, timing, traces))
            period_results[(rows, width, seed, policy)] = timing
            for block in timing["blocks"]:
                slots = [s for s in timing["telemetry"]["slots"]
                         if s["status"] == "sampled" and s.get("block") == block["id"]]
                points = [(s["query_start_s"] + s["query_end_s"]) / 2 for s in slots]
                bounds = [block["start_s"], *points, block["end_s"]]
                tables["periods.csv"].append(dict(
                    key=path.stem, policy=policy, rows=rows, width=width, seed=seed,
                    round=block["round"], position=block["position"], backend=block["backend"],
                    started_utc=block["started_utc"], finished_utc=block["finished_utc"],
                    wall_seconds=block["wall_seconds"], cuda_seconds=block["cuda_ms"] / 1000,
                    normalized_rows=block["normalized_rows"], in_period_samples=len(slots),
                    maximum_query_gap_s=max(b - a for a, b in zip(bounds, bounds[1:])),
                ))
            telemetry = timing["telemetry"]
        else:
            telemetry = result["qualification_nvml"]
        for slot in telemetry["slots"]:
            if slot["status"] not in ("sampled", "missed"):
                raise ValueError("Unknown NVML slot status")
            scheduled += 1
            sampled += slot["status"] == "sampled"
            missed += slot["status"] == "missed"
            if slot["status"] == "sampled":
                tables["device-samples.csv"].append(dict(
                    key=path.stem, policy=policy, rows=rows, width=width, seed=seed,
                    utc=slot["utc"], slot=slot["slot"], block=slot.get("block"),
                    in_period=bool(timing and slot.get("block") is not None), **slot["values"],
                ))
    units = tables["units.csv"]
    units.sort(key=lambda v: stamp(v["started_utc"]))
    if [v["key"] for v in units] != keys[:len(units)]:
        raise ValueError("Accepted checkpoints differ from the frozen queue")
    if any(stamp(a["finished_utc"]) > stamp(b["started_utc"]) for a, b in zip(units, units[1:])):
        raise ValueError("Checkpoint execution intervals overlap")
    for rows, width in c.PLAN["shapes"]:
        seen = set()
        for seed in (c.PLAN["qualification_seed"], *c.PLAN["timing_seeds"]):
            item = fingerprints.get((rows, width, seed))
            if item is not None:
                if seen & item[1]:
                    raise ValueError("Different seeds share an immutable-input digest")
                seen.update(item[1])
    for rows, width, seed in {(a, b, s) for a, b, s, _ in period_results}:
        spin = period_results.get((rows, width, seed, "spin"))
        blocking = period_results.get((rows, width, seed, "blocking"))
        if spin is not None and blocking is not None and spin["order"] != blocking["order"]:
            raise ValueError("Matched policies changed backend order")
    primary, screens = primary_outcomes(tables["backend-rates.csv"])
    tables["primary.csv"] = primary
    complete_cases = {
        (v["rows"], v["width"], v["seed"]) for v in primary if v["complete_policy_pair"]
    }
    measured_traces = [v for v in tables["traces.csv"] if v["kind"] == "measured"]
    stage_summary = {}
    for field in STAGE_FIELDS:
        values = [v[field] for v in measured_traces]
        stage_summary[field] = dict(total=sum(values), median=median(values), maximum=max(values, default=None))
    samples = [v for v in tables["device-samples.csv"] if v["in_period"]]
    def observations(field):
        return [v[field] for v in samples if v.get(field) is not None]
    validators = {
        Path(module.__file__).resolve() for module in tuple(sys.modules.values())
        if getattr(module, "__file__", None) and Path(module.__file__).suffix == ".py"
        and Path(module.__file__).resolve().is_relative_to(c.ROOT)
    }
    inventory = {c.PIN, r.PIN, c.ROOT / c.PLAN["instrumentation_path"], *validators}
    inventory.update(c.ROOT / name for name in controller)
    inventory.update(path for path in r.RAW.rglob("*") if path.is_file())
    periods = tables["periods.csv"]
    successful_keys = {v["key"] for v in units if v["status"] == "measured"}
    observed_controllers = {}
    for unit in units:
        observed_controllers[unit["campaign_revision"]] = observed_controllers.get(unit["campaign_revision"], 0) + 1
    controller_lineage = {}
    measurement_names = [name for name in c.CONTROL_NAMES if not name.endswith("/campaign.py")]
    for source_revision, count in sorted(observed_controllers.items()):
        source_controls = c.controller_for_revision(source_revision)
        controller_lineage[source_revision] = dict(
            record_count=count, controller_sha256=source_controls,
            measurement_files_equal_to_current=all(source_controls[name] == controller[name] for name in measurement_names),
        )
    summary = dict(
        campaign_revision=revision, controller_sha256=controller,
        observed_controller_counts=observed_controllers, controller_lineage=controller_lineage,
        local_validation_recoveries=[
            dict(key=v["key"], validator_campaign_revision=v["local_validator_revision"])
            for v in units if v["closing_origin"] == "local_validation_recovery"
        ],
        historical_revision=historical_revision, historical_source_sha256=manifest,
        instrumentation_revision=c.PLAN["instrumentation_revision"],
        instrumentation_path=c.PLAN["instrumentation_path"],
        instrumentation_sha256=c.PLAN["instrumentation_sha256"],
        validator_sha256={str(p.relative_to(c.ROOT)): r.ev.sha(p.read_bytes()) for p in sorted(validators)},
        registered_start_utc=c.PLAN["start_utc"], registered_end_utc=c.PLAN["end_utc"],
        closed_units=len(units), qualification_units=sum(v["seed"] == c.PLAN["qualification_seed"]
                                                      and v["status"] == "measured" for v in units),
        registered_qualification_units=len(c.PLAN["shapes"]) * len(c.PLAN["modes"]),
        timing_units=len(tables["cases.csv"]), registered_timing_units=len(c.PLAN["primary"]),
        complete_policy_pairs=len(complete_cases), matched_backend_pairs=sum(v["complete_policy_pair"] for v in primary),
        measured_trace_calls=len(measured_traces), primary_screen=screens,
        cpu_per_row_ratio_ceiling=c.PLAN["cpu_per_row_ratio_ceiling"],
        cuda_rate_ratio_floor=c.PLAN["cuda_rate_ratio_floor"],
        failed_units=[v["key"] for v in units if v["status"] != "measured"],
        missing_units=[key for key in keys if key not in successful_keys],
        sensor_slots=dict(scheduled=scheduled, sampled=sampled, missed=missed), stage_summary=stage_summary,
        resources=dict(
            checkpoint_wall_minutes=sum(stamp(v["finished_utc"]) - stamp(v["started_utc"]) for v in units) / 60,
            periods=len(periods), cuda_minutes=sum(v["cuda_seconds"] for v in periods) / 60,
            period_wall_minutes=sum(v["wall_seconds"] for v in periods) / 60,
            in_period_samples=len(samples), median_gpu_busy_pct=median(observations("gpu_busy_pct")),
            median_power_w=median(observations("power_w")),
            peak_period_vram_mib=max(observations("vram_used_mib"), default=None),
            peak_temperature_c=max(observations("temperature_c"), default=None),
            maximum_query_gap_s=max((v["maximum_query_gap_s"] for v in periods), default=None),
            observed_field_counts={field: len(observations(field)) for field in SENSOR_FIELDS},
        ),
    )
    return tables, summary, inventory


def csv_bytes(rows, fields):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def report_text(summary):
    lines = [
        "# CUDA end-event wait policy on one H100", "",
        f'The campaign is {summary["state"]}. {summary["timing_units"]}/{summary["registered_timing_units"]} timing units and {summary["qualification_units"]}/{summary["registered_qualification_units"]} fresh qualifications have closed receipts. {summary["complete_policy_pairs"]}/10 shape/seed cases have both policies.', "",
        "The spin arm requests an end event with timing enabled and blocking disabled. The blocking arm requests blocking enabled. Constructor requests are retained for every Replay instance. Both arms use the same host-stage instrumentation, streams, graph work, immutable inputs, captured residual binaries and four 24-second measured periods. Every accepted unit passed the recorded four-output and immutable-input checks.", "",
        "Each unit retains the controller revision that produced its measurement and its closing origin. The summary records every observed controller lineage and verifies the four measurement files against the current controller. Local validation recoveries bind the accepted canonical record to its preserved rejected source, original receipt and corrected validator source.", "",
        "Policy contrasts include temporal variation. The per-seed table records both remote checkpoint start timestamps, their absolute gap in seconds and each measurement's controller revision. Checkpoint starts precede that process's setup and numerical checks.", "",
        "## Registered operational screen", "",
        "For each backend and shape, every one of five matched seeds must use at most 50% of the spin arm's measured-burst main-thread CPU seconds per normalized row while retaining at least 99% of its median CUDA-event throughput. These are chosen operational criteria for this synthetic workload and recorded stack. A shape decision remains pending until all five pairs cover both backends.", "",
        "CPU per row is total measured-burst thread CPU time divided by total normalized rows in that backend's two measured periods. CUDA-event throughput is the median of the two period rates. Warm-up traces are exported with their own markers. Process CPU time is retained separately.", "",
        "| Rows | Output width | Backend | Complete seeds | CPU ratio median | Event-rate ratio median | Joint passes | Outcome |",
        "|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for shape in summary["primary_screen"]:
        for backend in shape["backends"]:
            lines.append(
                f'| {shape["rows"]:,} | {shape["width"]:,} | {backend["backend_label"]} | '
                f'{backend["complete_seed_pairs"]}/{backend["expected_seed_pairs"]} | '
                f'{number(backend["median_cpu_per_row_ratio"])} | {number(backend["median_cuda_rate_ratio"])} | '
                f'{backend["joint_passes"]}/{backend["complete_seed_pairs"]} | {backend["outcome"]} |'
            )
    if summary["local_validation_recoveries"]:
        lines.extend([
            "",
            "Collection paused after the first spin timing while the local qualification-decoding validator was corrected. Its completed GPU record was recovered from the preserved rejected evidence. The first pair's checkpoint-start gap includes that repair pause, and the pair contributes to the registered outcomes.",
        ])
    lines.extend([
        "", "[Every seed/backend ratio and criterion](primary.csv) · [Absolute backend rates and CPU accounting](backend-rates.csv) · [Policy fusion rates](cases.csv) · [Both backend orders](orders.csv)", "",
        "Missing policies remain blank in the per-seed table. Every completed pair remains in the calculation regardless of its result. The seed pairs and counterbalanced policy order give a bounded comparison with temporal variation. The constructor requests and pinned PyTorch binding document the intervention, and the measurements describe its observed behavior.", "",
        "## Host stages and resources", "",
        f'{summary["measured_trace_calls"]} instrumented calls belong to measured periods.', "",
        "| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |",
        "|---|---:|---:|---:|",
    ])
    for name, values in summary["stage_summary"].items():
        lines.append(f'| {name} | {number(values["total"])} | {number(values["median"])} | {number(values["maximum"])} |')
    lines.extend([
        "", "Host-stage wall intervals overlap GPU execution. Synchronization duration can include GPU work and other delays. Wall minus thread CPU time is unclassified blocking or off-CPU time. These counters retain their recorded scopes and do not identify the underlying scheduler, driver or device cause.", "",
        "[Requested end-event flags](event-requests.csv) · [Per-call traces](traces.csv) · [Windows and cgroup observations](windows.csv) · [Periods and sample coverage](periods.csv)", "",
    ])
    resource = summary["resources"]
    if resource["periods"]:
        lines.extend([
            f'The checkpoint intervals cover {resource["checkpoint_wall_minutes"]:.2f} minutes. {resource["periods"]} measured periods contain {resource["cuda_minutes"]:.2f} CUDA-event minutes and {resource["period_wall_minutes"]:.2f} wall minutes.', "",
            f'{resource["in_period_samples"]} in-period NVML observations have median GPU activity {resource["median_gpu_busy_pct"]}%, median power {number(resource["median_power_w"])} W and peak residency {resource["peak_period_vram_mib"]/1024:.2f} GiB. Sample counts, boundary-inclusive query gaps and per-field observation counts remain available.', "",
        ])
    slots = summary["sensor_slots"]
    lines.extend([
        f'{slots["sampled"]}/{slots["scheduled"]} scheduled NVML slots were sampled and {slots["missed"]} were missed. Original query errors and absent metric values remain in the raw JSON.', "",
        f'{len(summary["missing_units"])} registered units are uncompleted or unsuccessful. Their keys and failed units are listed in the summary.', "",
        "[Registered protocol](../../experiments/event-wait-policy/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and hashes](units.csv) · [NVML observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)", "",
        "Rebuild with python3 experiments/event-wait-policy/report.py. Add --closed when collection closes and use --verify to reconstruct the exports byte for byte. The audit validates source and constructor identities, scientific gates, same-input pairing, fresh-seed independence, trace containment, receipts, queue order and nonoverlapping checkpoint intervals.", "",
    ])
    return "\n".join(lines).encode()


COMMON = ["key", "policy", "rows", "width", "seed"]
TABLE_FIELDS = {
    "units.csv": [*COMMON, "status", "started_utc", "finished_utc", "sha256", "compute_processes_before", "compute_processes_after", "campaign_revision", "controller_manifest_sha256", "closing_origin", "local_validator_revision"],
    "cases.csv": [*COMMON, "split_rows_s", "fused_rows_s", "wall_gain_pct", "split_cuda_rows_s", "fused_cuda_rows_s", "cuda_gain_pct"],
    "backend-rates.csv": [*COMMON, "backend", "backend_label", "normalized_rows", "measured_calls", "thread_cpu_seconds", "process_cpu_seconds", "thread_cpu_seconds_per_row", "process_cpu_seconds_per_row", "wall_rows_s", "cuda_rows_s", "wall_seconds", "cuda_seconds", "started_utc", "finished_utc", "campaign_revision"],
    "primary.csv": [
        "rows", "width", "seed", "backend", "backend_label", "complete_policy_pair",
        "spin_thread_cpu_seconds_per_row", "spin_thread_cpu_seconds", "spin_normalized_rows", "spin_cuda_rows_s", "spin_wall_rows_s",
        "blocking_thread_cpu_seconds_per_row", "blocking_thread_cpu_seconds", "blocking_normalized_rows", "blocking_cuda_rows_s", "blocking_wall_rows_s",
        "spin_started_utc", "spin_finished_utc", "spin_campaign_revision",
        "blocking_started_utc", "blocking_finished_utc", "blocking_campaign_revision", "policy_start_gap_seconds",
        "cpu_per_row_ratio", "cuda_rate_ratio", "wall_rate_ratio", "evaluable", "cpu_criterion_passed", "cuda_criterion_passed", "operational_screen_passed",
    ],
    "orders.csv": [*COMMON, "round", "first", "second", "split_rows_s", "split_cuda_rows_s", "split_thread_cpu_seconds_per_row", "fused_rows_s", "fused_cuda_rows_s", "fused_thread_cpu_seconds_per_row", "wall_gain_pct", "cuda_gain_pct"],
    "periods.csv": [*COMMON, "round", "position", "backend", "started_utc", "finished_utc", "wall_seconds", "cuda_seconds", "normalized_rows", "in_period_samples", "maximum_query_gap_s"],
    "device-samples.csv": [*COMMON, "utc", "slot", "block", "in_period", *SENSOR_FIELDS],
    "traces.csv": [*COMMON, "window", "kind", "backend", "round", "position", "call", "call_start_ns", "call_end_ns", "cuda_seconds", "call_wall_seconds", "prefix_seconds", "begin_record_seconds", "enqueue_seconds", "end_record_seconds", "synchronize_seconds", "elapsed_query_seconds", "suffix_seconds", "thread_cpu_seconds", "process_cpu_seconds", "unclassified_wall_minus_thread_cpu_seconds", "voluntary_switches", "involuntary_switches", "minor_faults", "major_faults"],
    "windows.csv": [*COMMON, "sequence", "kind", "backend", "round", "position", "wall_seconds", "cuda_seconds", "normalized_rows", "trace_calls", "cgroup_before", "cgroup_after"],
    "event-requests.csv": [*COMMON, "request", "enable_timing", "blocking", "interprocess"],
}


def build(closed=False, verify=False):
    tables, summary, inventory = audit()
    if verify:
        saved_state = r.read(c.OUT / "summary.json")["state"]
        closed = saved_state in ("closed", "complete")
        paused = saved_state == "paused"
    else:
        paused = r.MARKER.exists()
    if not summary["missing_units"]:
        summary["state"] = "complete"
    elif closed:
        summary["state"] = "closed"
    elif paused:
        summary["state"] = "paused"
    else:
        summary["state"] = "collecting"
    outputs = {name: csv_bytes(tables[name], fields) for name, fields in TABLE_FIELDS.items()}
    outputs["summary.json"] = (json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    outputs["REPORT.md"] = report_text(summary)
    payloads = {str(path.relative_to(c.ROOT)): path.read_bytes() for path in inventory}
    payloads.update({str((c.OUT / name).relative_to(c.ROOT)): value for name, value in outputs.items()})
    outputs["SHA256SUMS"] = "".join(r.ev.sha(value) + "  " + name + "\n" for name, value in sorted(payloads.items())).encode()
    if verify:
        for name, value in outputs.items():
            if (c.OUT / name).read_bytes() != value:
                raise ValueError("Rebuilt export differs for " + name)
    else:
        c.OUT.mkdir(parents=True, exist_ok=True)
        for name, value in outputs.items():
            r.io_utils.atomic(c.OUT / name, value)
    print(summary["state"], summary["qualification_units"], "qualifications", summary["timing_units"],
          "timing units", summary["complete_policy_pairs"], "policy pairs", summary["measured_trace_calls"],
          "measured trace calls", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", action="store_true")
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    build(closed=options.closed, verify=options.verify)
