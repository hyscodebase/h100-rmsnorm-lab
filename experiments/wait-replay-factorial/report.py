"""Audit the registered wait-policy/replay factorial and whole-window CPU outcomes."""
import argparse
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import statistics
import sys

import campaign as c
from sustained_sensors import FIELDS as SENSOR_FIELDS

r = c.original
SPLIT, FUSED = r.d.chain.SPLIT, r.d.chain.FUSED
BACKENDS = (("split", SPLIT), ("fused", FUSED))
ARMS = ("A", "B", "C", "D")
CLOCK_FIELDS = (
    "scope", "kind", "wall_start_ns", "wall_end_ns", "wall_ns",
    "thread_cpu_start_ns", "thread_cpu_end_ns", "thread_cpu_ns",
    "process_cpu_start_ns", "process_cpu_end_ns", "process_cpu_ns",
)
CPU_FIELDS = (
    "inner_wall_seconds", "thread_cpu_seconds", "process_cpu_seconds",
    "wrapper_wall_seconds", "wrapper_thread_cpu_seconds", "wrapper_process_cpu_seconds",
    "outside_inner_wall_seconds", "outside_inner_thread_cpu_seconds", "outside_inner_process_cpu_seconds",
)
ARM_VALUE_FIELDS = (
    "replays_per_stream", "requested_wait_policy", "normalized_rows", "thread_cpu_seconds",
    "thread_cpu_seconds_per_row", "process_cpu_seconds_per_row", "wall_rows_s", "cuda_rows_s",
    "started_utc", "finished_utc", "campaign_revision", "controller_manifest_sha256",
)


def stamp(value):
    return datetime.fromisoformat(value).timestamp()


def median(values):
    return statistics.median(values) if values else None


def closing_receipt(path, record):
    entries = [r.read(p) for p in sorted((r.RAW / "attempts").glob(path.stem + "-*.json"))]
    digest = r.ev.sha(path.read_bytes())
    closed = [entry for entry in entries if entry.get("status") == "closed"
              and entry.get("record_sha256") == digest
              and entry.get("producing_attempt") == record["attempt"]]
    producers = [entry for entry in entries if entry.get("attempt") == record["attempt"]
                 and entry.get("cache_only") is False]
    if len(closed) != 1 or len(producers) != 1:
        raise ValueError("Missing unique producing/closing receipt for " + path.stem)
    close = closed[0]
    if close.get("key") != path.stem or producers[0].get("key") != path.stem:
        raise ValueError("Receipt key differs")
    if close.get("origin") == "computed":
        if close.get("cache_only") is not False or close.get("attempt") != record["attempt"]:
            raise ValueError("Computed closing receipt has an invalid producer")
    elif close.get("origin") == "cached":
        if close.get("cache_only") is not True:
            raise ValueError("Cached closing receipt is not cache-only")
    else:
        raise ValueError("Unexpected closing origin in this fresh study")
    return digest, close


def cpu_values(scientific):
    inner, wrapper = scientific["cpu_envelope"], scientific["wrapper_cpu_envelope"]
    return dict(
        inner_wall_seconds=inner["wall_ns"] / 1e9,
        thread_cpu_seconds=inner["thread_cpu_ns"] / 1e9,
        process_cpu_seconds=inner["process_cpu_ns"] / 1e9,
        wrapper_wall_seconds=wrapper["wall_ns"] / 1e9,
        wrapper_thread_cpu_seconds=wrapper["thread_cpu_ns"] / 1e9,
        wrapper_process_cpu_seconds=wrapper["process_cpu_ns"] / 1e9,
        outside_inner_wall_seconds=(wrapper["wall_ns"] - inner["wall_ns"]) / 1e9,
        outside_inner_thread_cpu_seconds=(wrapper["thread_cpu_ns"] - inner["thread_cpu_ns"]) / 1e9,
        outside_inner_process_cpu_seconds=(wrapper["process_cpu_ns"] - inner["process_cpu_ns"]) / 1e9,
    )


def sum_cpu_values(blocks):
    totals = {}
    for name in ("cpu_envelope", "wrapper_cpu_envelope"):
        totals[name] = {field: sum(block[name][field] for block in blocks)
                        for field in ("wall_ns", "thread_cpu_ns", "process_cpu_ns")}
    return cpu_values(totals)


def window_rows(key, arm, rows, width, seed, result):
    c.verify_diagnostics(result, arm, rows, width)
    timing = result["timing"]
    output = []
    if timing is None:
        return output
    for index, window in enumerate(result["diagnostics"]["windows"]):
        block = timing["blocks"][index // 2]
        scientific = block if index % 2 else block["warmup"]
        inner, wrapper = window["cpu_envelope"], window["wrapper_cpu_envelope"]
        output.append(dict(
            key=key, arm=arm, rows=rows, width=width, seed=seed,
            sequence=index, kind=window["kind"], backend=block["backend"],
            round=block["round"], position=block["position"],
            minimum_seconds=window["minimum_seconds"], origin_perf_counter_s=window["origin_perf_counter_s"],
            start_s=scientific["start_s"], end_s=scientific["end_s"],
            wall_seconds=window["wall_seconds"], cuda_seconds=window["cuda_ms"] / 1000,
            normalized_rows=window["normalized_rows"], bursts=len(scientific["bursts"]),
            overrun_seconds=window["wall_seconds"] - window["minimum_seconds"],
            native_burst_before=window["native_burst_before"], native_burst_after=window["native_burst_after"],
            cgroup_before=json.dumps(window["cgroup_before"], sort_keys=True),
            cgroup_after=json.dumps(window["cgroup_after"], sort_keys=True),
            **{"inner_" + field: inner[field] for field in CLOCK_FIELDS},
            **{"wrapper_" + field: wrapper[field] for field in CLOCK_FIELDS},
            **cpu_values(scientific),
        ))
    return output


def backend_rates(key, arm, rows, width, seed, timing):
    output = []
    work = c.expected_contract(arm, rows, width)
    configuration = c.arm_configuration(arm, rows, width)
    for label, backend in BACKENDS:
        blocks = [block for block in timing["blocks"] if block["backend"] == backend]
        if len(blocks) != 2:
            raise ValueError("A backend requires two complete measured periods")
        normalized_rows = sum(block["normalized_rows"] for block in blocks)
        bursts = sum(len(block["bursts"]) for block in blocks)
        if normalized_rows != bursts * work["normalized_rows_per_burst"]:
            raise ValueError("Whole-window CPU denominator differs from actual replay work")
        values = sum_cpu_values(blocks)
        wall_rate = median([block["normalized_rows"] / block["wall_seconds"] for block in blocks])
        if not math.isclose(wall_rate, timing["median_rows_per_second"][backend], rel_tol=1e-12):
            raise ValueError("Reported median wall rate differs from the two actual periods")
        output.append(dict(
            key=key, arm=arm, rows=rows, width=width, seed=seed,
            backend=backend, backend_label=label, requested_wait_policy=configuration["wait_policy"],
            primary_cpu_scope=configuration["primary_cpu_scope"]["name"],
            replays_per_stream=work["replays_per_stream_per_burst"], normalized_rows=normalized_rows,
            measured_bursts=bursts, cuda_graph_launches=bursts * work["cuda_graph_launches_per_burst"],
            graph_launches_per_row=bursts * work["cuda_graph_launches_per_burst"] / normalized_rows,
            host_synchronize_calls=bursts, synchronize_calls_per_row=bursts / normalized_rows,
            control_event_records=bursts * work["control_event_records_per_burst"],
            control_event_records_per_row=bursts * work["control_event_records_per_burst"] / normalized_rows,
            stream_completion_event_records=bursts * work["stream_completion_event_records_per_burst"],
            stream_completion_event_records_per_row=bursts * work["stream_completion_event_records_per_burst"] / normalized_rows,
            **values,
            thread_cpu_seconds_per_row=values["thread_cpu_seconds"] / normalized_rows,
            process_cpu_seconds_per_row=values["process_cpu_seconds"] / normalized_rows,
            wrapper_thread_cpu_seconds_per_row=values["wrapper_thread_cpu_seconds"] / normalized_rows,
            wrapper_process_cpu_seconds_per_row=values["wrapper_process_cpu_seconds"] / normalized_rows,
            outside_inner_thread_cpu_seconds_per_row=values["outside_inner_thread_cpu_seconds"] / normalized_rows,
            outside_inner_process_cpu_seconds_per_row=values["outside_inner_process_cpu_seconds"] / normalized_rows,
            wall_rows_s=wall_rate,
            cuda_rows_s=median([block["normalized_rows"] / (block["cuda_ms"] / 1000) for block in blocks]),
            wall_seconds=sum(block["wall_seconds"] for block in blocks),
            cuda_seconds=sum(block["cuda_ms"] / 1000 for block in blocks),
        ))
    return output


def order_rates(key, arm, rows, width, seed, timing):
    output = []
    for turn, sequence in enumerate(timing["order"]):
        blocks = {block["backend"]: block for block in timing["blocks"] if block["round"] == turn}
        if set(blocks) != {SPLIT, FUSED}:
            raise ValueError("A backend order is incomplete")
        item = dict(key=key, arm=arm, rows=rows, width=width, seed=seed,
                    round=turn, first=sequence[0], second=sequence[1])
        for label, backend in BACKENDS:
            block = blocks[backend]
            item[label + "_rows_s"] = block["normalized_rows"] / block["wall_seconds"]
            item[label + "_cuda_rows_s"] = block["normalized_rows"] / (block["cuda_ms"] / 1000)
            item[label + "_thread_cpu_seconds_per_row"] = block["cpu_envelope"]["thread_cpu_ns"] / 1e9 / block["normalized_rows"]
        item["wall_gain_pct"] = 100 * (item["fused_rows_s"] / item["split_rows_s"] - 1)
        item["cuda_gain_pct"] = 100 * (item["fused_cuda_rows_s"] / item["split_cuda_rows_s"] - 1)
        output.append(item)
    return output


def outcomes(arm_rows):
    indexed = {(v["rows"], v["width"], v["seed"], v["backend"], v["arm"]): v for v in arm_rows}
    if len(indexed) != len(arm_rows):
        raise ValueError("Duplicate arm/backend estimate")
    primary, factorial, screens = [], [], []
    for rows, width in c.PLAN["shapes"]:
        for seed in c.PLAN["timing_seeds"]:
            for label, backend in BACKENDS:
                values = {arm: indexed.get((rows, width, seed, backend, arm)) for arm in ARMS}
                complete = all(value is not None for value in values.values())
                item = dict(rows=rows, width=width, seed=seed, backend=backend, backend_label=label,
                            reference_arm="A", candidate_arm="D", complete_arm_set=complete,
                            complete_primary_pair=values["A"] is not None and values["D"] is not None)
                for arm, value in values.items():
                    if value is not None:
                        item.update({arm + "_" + name: value[name] for name in ARM_VALUE_FIELDS if name in value})
                reference, changed = values["A"], values["D"]
                if item["complete_primary_pair"]:
                    cpu = reference["thread_cpu_seconds_per_row"]
                    ratio = changed["thread_cpu_seconds_per_row"] / cpu if cpu > 0 else None
                    item.update(
                        cpu_per_row_ratio=ratio,
                        wall_rate_ratio=changed["wall_rows_s"] / reference["wall_rows_s"],
                        cuda_rate_ratio=changed["cuda_rows_s"] / reference["cuda_rows_s"],
                        evaluable=ratio is not None,
                        cpu_criterion_passed=ratio <= c.PLAN["cpu_per_row_ratio_ceiling"] if ratio is not None else None,
                        wall_criterion_passed=changed["wall_rows_s"] / reference["wall_rows_s"] >= c.PLAN["wall_rate_ratio_floor"],
                        cuda_criterion_passed=changed["cuda_rows_s"] / reference["cuda_rows_s"] >= c.PLAN["cuda_rate_ratio_floor"],
                    )
                    item["operational_screen_passed"] = (
                        all(item[field] for field in ("cpu_criterion_passed", "wall_criterion_passed", "cuda_criterion_passed"))
                        if ratio is not None else None
                    )
                    if reference.get("started_utc") and changed.get("started_utc"):
                        item["A_D_start_gap_seconds"] = abs(stamp(changed["started_utc"]) - stamp(reference["started_utc"]))
                if complete and all(value.get("started_utc") for value in values.values()):
                    starts = [stamp(value["started_utc"]) for value in values.values()]
                    item["four_arm_start_span_seconds"] = max(starts) - min(starts)
                primary.append(item)
                interaction = {name: item[name] for name in ("rows", "width", "seed", "backend", "backend_label", "complete_arm_set")}
                for arm, value in values.items():
                    if value is not None:
                        interaction[arm + "_thread_cpu_ns_per_row"] = value["thread_cpu_seconds_per_row"] * 1e9
                if complete:
                    y = {arm: interaction[arm + "_thread_cpu_ns_per_row"] for arm in ARMS}
                    interaction.update(
                        blocking_minus_spin_R32_ns_per_row=y["B"] - y["A"],
                        blocking_minus_spin_selected_R_ns_per_row=y["D"] - y["C"],
                        interaction_ns_per_row=(y["D"] - y["C"]) - (y["B"] - y["A"]),
                    )
                factorial.append(interaction)
        backend_screens = []
        for label, backend in BACKENDS:
            group = [v for v in primary if (v["rows"], v["width"], v["backend"]) == (rows, width, backend)]
            complete = [v for v in group if v["complete_arm_set"]]
            evaluable = [v for v in complete if v.get("evaluable")]
            expected = len(c.PLAN["timing_seeds"])
            if len(complete) < expected:
                outcome = "pending"
            elif len(evaluable) < expected:
                outcome = "not evaluable"
            else:
                outcome = "passes" if all(v["operational_screen_passed"] for v in evaluable) else "does not pass"
            backend_screens.append(dict(
                backend=backend, backend_label=label, complete_seed_sets=len(complete),
                complete_primary_pairs=sum(v["complete_primary_pair"] for v in group),
                evaluable_seed_sets=len(evaluable), expected_seed_sets=expected,
                cpu_passes=sum(bool(v.get("cpu_criterion_passed")) for v in complete),
                wall_passes=sum(bool(v.get("wall_criterion_passed")) for v in complete),
                cuda_passes=sum(bool(v.get("cuda_criterion_passed")) for v in complete),
                joint_passes=sum(bool(v.get("operational_screen_passed")) for v in complete),
                median_cpu_per_row_ratio=median([v["cpu_per_row_ratio"] for v in evaluable]),
                median_wall_rate_ratio=median([v["wall_rate_ratio"] for v in complete]),
                median_cuda_rate_ratio=median([v["cuda_rate_ratio"] for v in complete]),
                outcome=outcome,
            ))
        decisions = [item["outcome"] for item in backend_screens]
        if "pending" in decisions:
            outcome = "pending"
        elif "not evaluable" in decisions:
            outcome = "not evaluable"
        else:
            outcome = "passes" if all(value == "passes" for value in decisions) else "does not pass"
        screens.append(dict(rows=rows, width=width, selected_replays=c.expected_contract("D", rows, width)["replays_per_stream_per_burst"],
                            outcome=outcome, backends=backend_screens))
    return primary, factorial, screens


def fingerprint_set(result):
    values = result["numerical"]["source_fingerprints"]
    return {values["weight_sha256"], *values["projection_weight_sha256"],
            *(value for pair in values["stream_input_sha256"] for value in pair)}


def audit():
    c.contract.require_registered(c.PLAN)
    verified_selection = c.verify_selection_evidence()
    selection_inputs = [c.ROOT / "results/replay-strategy" / name
                        for name in ("summary.json", "primary.csv", "source-pin.json")]
    selection_hashes = {str(path.relative_to(c.ROOT)): r.ev.sha(path.read_bytes()) for path in selection_inputs}
    revision, controller, historical_revision, manifest, _ = c.campaign_sources()
    expected = list(c.jobs())
    required = {(arm, rows, width, seed) for rows, width in c.PLAN["shapes"]
                for seed in (c.PLAN["qualification_seed"], *c.PLAN["timing_seeds"]) for arm in ARMS}
    if len(expected) != len(required) or set(expected) != required:
        raise ValueError("Frozen queue does not cover each selected shape, seed and factorial arm exactly once")
    by_key = {c.key(*job): job for job in expected}
    if len(by_key) != len(expected):
        raise ValueError("Frozen queue contains duplicate unit keys")
    keys = list(by_key)
    tables = {name: [] for name in TABLE_FIELDS}
    fingerprints, timings = {}, {}
    scheduled = sampled = missed = 0
    for path in sorted((r.RAW / "records").glob("*.json")):
        if path.stem not in by_key:
            raise ValueError("Unregistered checkpoint " + path.stem)
        arm, rows, width, seed = by_key[path.stem]
        c.select_mode(arm)
        record = r.read(path)
        c.validate(rows, width, seed, record, r.qualification_bytes(rows, width, seed))
        digest, close = closing_receipt(path, record)
        tables["units.csv"].append(dict(
            key=path.stem, arm=arm, rows=rows, width=width, seed=seed,
            status=record["status"], started_utc=record["started_utc"], finished_utc=record["finished_utc"],
            sha256=digest, producing_attempt=record["attempt"], closing_attempt=close["attempt"],
            compute_processes_before=record.get("before", {}).get("compute_processes"),
            compute_processes_after=record.get("after", {}).get("compute_processes"),
            campaign_revision=record["campaign_revision"], controller_manifest_sha256=record["controller_manifest_sha256"],
            closing_origin=close["origin"],
        ))
        if record["status"] != "measured":
            continue
        result = record["result"]
        identity = (rows, width, seed)
        fp = result["numerical"]["source_fingerprints"]
        if identity in fingerprints and fingerprints[identity][0] != fp:
            raise ValueError("Matched factorial arms use different immutable inputs")
        fingerprints[identity] = (fp, fingerprint_set(result))
        configuration = c.arm_configuration(arm, rows, width)
        work = result["replay_contract"]
        if work != c.expected_contract(arm, rows, width):
            raise ValueError("Recorded replay work differs from its arm")
        common = dict(key=path.stem, arm=arm, rows=rows, width=width, seed=seed)
        tables["replay-contracts.csv"].append(dict(
            **common, **work, requested_wait_policy=configuration["wait_policy"],
            measured_period_seconds=configuration["measured_period_seconds"], warmup_seconds=configuration["warmup_seconds"],
            observation_profile=configuration["observation_profile"],
            primary_cpu_scope=json.dumps(configuration["primary_cpu_scope"], sort_keys=True),
            secondary_cpu_scope=configuration["secondary_cpu_scope"],
            native_functions=json.dumps(configuration["native_functions"], sort_keys=True),
            configuration_sha256=r.ev.sha(r.ev.canonical(result["configuration_contract"])),
        ))
        for probe in result["qualification_replay_checks"]:
            tables["qualification-probes.csv"].append(dict(**common, **probe))
        for index, request in enumerate(result["event_wait"]["end_event_requests"]):
            tables["event-requests.csv"].append(dict(
                **common, request=index, requested_wait_policy=result["event_wait"]["policy"], **request,
            ))
        windows = window_rows(path.stem, arm, rows, width, seed, result)
        tables["windows.csv"].extend(windows)
        timing = result["timing"]
        if timing is not None:
            rates = backend_rates(path.stem, arm, rows, width, seed, timing)
            for values in rates:
                values.update(started_utc=record["started_utc"], finished_utc=record["finished_utc"],
                              campaign_revision=record["campaign_revision"],
                              controller_manifest_sha256=record["controller_manifest_sha256"])
            tables["arm-rates.csv"].extend(rates)
            tables["orders.csv"].extend(order_rates(path.stem, arm, rows, width, seed, timing))
            timings[(rows, width, seed, arm)] = timing
            for block in timing["blocks"]:
                bursts = len(block["bursts"])
                graphs = bursts * work["cuda_graph_launches_per_burst"]
                normalized_rows = bursts * work["normalized_rows_per_burst"]
                if (block["attempted_graphs"] != graphs or block["completed_graphs"] != graphs
                        or block["normalized_rows"] != normalized_rows):
                    raise ValueError("Period work differs from B × streams × R × pairs × rows")
                slots = [slot for slot in timing["telemetry"]["slots"]
                         if slot["status"] == "sampled" and slot.get("block") == block["id"]]
                points = [(slot["query_start_s"] + slot["query_end_s"]) / 2 for slot in slots]
                bounds = [block["start_s"], *points, block["end_s"]]
                tables["periods.csv"].append(dict(
                    **common, round=block["round"], position=block["position"], backend=block["backend"],
                    started_utc=block["started_utc"], finished_utc=block["finished_utc"],
                    minimum_seconds=configuration["measured_period_seconds"],
                    overrun_seconds=block["wall_seconds"] - configuration["measured_period_seconds"],
                    wall_seconds=block["wall_seconds"], cuda_seconds=block["cuda_ms"] / 1000,
                    normalized_rows=normalized_rows, bursts=bursts,
                    replays_per_stream=work["replays_per_stream_per_burst"],
                    cuda_graph_launches=graphs, graph_launches_per_row=graphs / normalized_rows,
                    host_synchronize_calls=bursts, synchronize_calls_per_row=bursts / normalized_rows,
                    control_event_records=bursts * work["control_event_records_per_burst"],
                    control_event_records_per_row=bursts * work["control_event_records_per_burst"] / normalized_rows,
                    stream_completion_event_records=bursts * work["stream_completion_event_records_per_burst"],
                    stream_completion_event_records_per_row=bursts * work["stream_completion_event_records_per_burst"] / normalized_rows,
                    in_period_samples=len(slots), maximum_query_gap_s=max(b - a for a, b in zip(bounds, bounds[1:])),
                    **cpu_values(block),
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
                    **common, utc=slot["utc"], slot=slot["slot"], block=slot.get("block"),
                    in_period=bool(timing is not None and slot.get("block") is not None), **slot["values"],
                ))
    units = tables["units.csv"]
    units.sort(key=lambda value: stamp(value["started_utc"]))
    if [value["key"] for value in units] != keys[:len(units)]:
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
    for rows, width, seed in {(a, b, seed) for a, b, seed, _ in timings}:
        matched = [timings[(rows, width, seed, arm)] for arm in ARMS if (rows, width, seed, arm) in timings]
        if any(value["order"] != matched[0]["order"] for value in matched[1:]):
            raise ValueError("Matched factorial arms changed backend order")
    primary, factorial, screens = outcomes(tables["arm-rates.csv"])
    tables["primary.csv"], tables["factorial.csv"] = primary, factorial
    validators = {
        Path(module.__file__).resolve() for module in tuple(sys.modules.values())
        if getattr(module, "__file__", None) and Path(module.__file__).suffix == ".py"
        and Path(module.__file__).resolve().is_relative_to(c.ROOT)
    }
    inventory = {c.PIN, r.PIN, Path(__file__).resolve(), *validators, *selection_inputs}
    inventory.update(c.ROOT / name for name in controller)
    inventory.update(path for path in r.RAW.rglob("*") if path.is_file())
    samples = [value for value in tables["device-samples.csv"] if value["in_period"]]
    def observations(field):
        return [value[field] for value in samples if value.get(field) is not None]
    successful = {value["key"] for value in units if value["status"] == "measured"}
    observed_controllers = {}
    for unit in units:
        observed_controllers[unit["campaign_revision"]] = observed_controllers.get(unit["campaign_revision"], 0) + 1
    periods = tables["periods.csv"]
    summary = dict(
        study_id=c.PLAN["study_id"], registered=c.PLAN["registered"], selection=c.PLAN["selection"],
        selection_evidence=dict(selected_replays=verified_selection, input_sha256=selection_hashes),
        campaign_revision=revision, controller_sha256=controller,
        historical_revision=historical_revision, historical_source_sha256=manifest,
        observed_controller_counts=observed_controllers,
        validator_sha256={str(path.relative_to(c.ROOT)): r.ev.sha(path.read_bytes()) for path in sorted(validators)},
        registered_start_utc=c.PLAN["start_utc"], registered_end_utc=c.PLAN["end_utc"],
        observation_profile=c.PLAN["observation_profile"], primary_cpu_scope=c.contract.INNER_SCOPE,
        secondary_cpu_scope=c.contract.OUTER_SCOPE, period_seconds=c.PLAN["period_seconds"],
        warmup_seconds=c.PLAN["warmup_seconds"], closed_units=len(units),
        qualification_units=sum(value["seed"] == c.PLAN["qualification_seed"] and value["status"] == "measured" for value in units),
        registered_qualification_units=sum(job[3] == c.PLAN["qualification_seed"] for job in expected),
        timing_units=len(tables["arm-rates.csv"]) // len(BACKENDS),
        registered_timing_units=sum(job[3] != c.PLAN["qualification_seed"] for job in expected),
        complete_arm_sets=sum(all((rows, width, seed, arm) in timings for arm in ARMS)
                              for rows, width in c.PLAN["shapes"] for seed in c.PLAN["timing_seeds"]),
        registered_arm_sets=len(c.PLAN["shapes"]) * len(c.PLAN["timing_seeds"]),
        complete_primary_backend_pairs=sum(value["complete_primary_pair"] for value in primary),
        primary_screen=screens, qualification_replay_probes=len(tables["qualification-probes.csv"]),
        cpu_per_row_ratio_ceiling=c.PLAN["cpu_per_row_ratio_ceiling"],
        wall_rate_ratio_floor=c.PLAN["wall_rate_ratio_floor"], cuda_rate_ratio_floor=c.PLAN["cuda_rate_ratio_floor"],
        failed_units=[value["key"] for value in units if value["status"] != "measured"],
        missing_units=[key for key in keys if key not in successful],
        sensor_slots=dict(scheduled=scheduled, sampled=sampled, missed=missed),
        table_rows={name: len(values) for name, values in tables.items()},
        resources=dict(
            checkpoint_wall_minutes=sum(stamp(value["finished_utc"]) - stamp(value["started_utc"]) for value in units) / 60,
            periods=len(periods), cuda_minutes=sum(value["cuda_seconds"] for value in periods) / 60,
            period_wall_minutes=sum(value["wall_seconds"] for value in periods) / 60,
            whole_window_thread_cpu_seconds=sum(value["thread_cpu_seconds"] for value in periods),
            whole_window_process_cpu_seconds=sum(value["process_cpu_seconds"] for value in periods),
            wrapper_thread_cpu_seconds=sum(value["wrapper_thread_cpu_seconds"] for value in periods),
            wrapper_process_cpu_seconds=sum(value["wrapper_process_cpu_seconds"] for value in periods),
            outside_inner_thread_cpu_seconds=sum(value["outside_inner_thread_cpu_seconds"] for value in periods),
            outside_inner_process_cpu_seconds=sum(value["outside_inner_process_cpu_seconds"] for value in periods),
            in_period_samples=len(samples), median_gpu_busy_pct=median(observations("gpu_busy_pct")),
            median_power_w=median(observations("power_w")),
            peak_period_vram_mib=max(observations("vram_used_mib"), default=None),
            peak_temperature_c=max(observations("temperature_c"), default=None),
            maximum_query_gap_s=max((value["maximum_query_gap_s"] for value in periods), default=None),
            observed_field_counts={field: len(observations(field)) for field in SENSOR_FIELDS},
        ),
    )
    return tables, summary, inventory


def csv_bytes(rows, fields):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def report_text(summary):
    seeds = len(c.PLAN["timing_seeds"])
    lines = [
        "# Wait policy × replay grouping with whole-window CPU accounting", "",
        f'The campaign is {summary["state"]}. {summary["timing_units"]}/{summary["registered_timing_units"]} timing units and {summary["qualification_units"]}/{summary["registered_qualification_units"]} arm-specific qualifications have closed receipts. {summary["complete_arm_sets"]}/{summary["registered_arm_sets"]} shape/seed sets cover all four arms.', "",
        "A uses R32 with a spin end-event request. B uses R32 with a blocking request. C uses the selected replay count with a spin request. D uses the selected count with a blocking request. The audit reconstructs the largest passing R8-before-R1 selection from the completed prior replay study's primary data and summary, checks its reviewed Git publication revision and file hashes, and retains all three selection input files in the inventory. Candidate selection and publication provenance are retained in the registered plan and summary. The four Williams rows balance arm positions and first-order predecessor assignments across the fresh seeds.", "",
        "Each arm captures the same 32-pair graphs and uses eight streams. A burst launches 8 × R graphs and processes 8 × R × 32 × input rows normalized rows. Actual completed bursts and rows determine each period's denominator. R changes grouping, the queue trajectory and control-event/synchronization frequency together. Graph launches per normalized row remain constant.", "",
        "## Chosen operational criteria", "",
        f'D/A must use at most {100 * summary["cpu_per_row_ratio_ceiling"]:g}% of A whole-inner-window calling-thread CPU per normalized row and retain at least {100 * summary["wall_rate_ratio_floor"]:g}% of A wall throughput and {100 * summary["cuda_rate_ratio_floor"]:g}% of A coordinated CUDA-event throughput. Every one of {seeds} fresh seeds must meet all three criteria for both backends. The shape decision stays pending until every four-arm seed set is complete. These thresholds are chosen operational criteria for the recorded workload and stack.', "",
        "CPU per row sums the historical collect_window calling-thread CPU counter deltas over the backend's two measured periods and divides by their summed actual normalized rows. This inner interval includes native burst execution and between-burst collector bookkeeping. It excludes cgroup reads and outer diagnostic metadata. CPU counters are sampled at window boundaries and Replay.burst retains its native callable. This whole-window scope differs from the prior replay study's measured-burst CPU scope and the CPU estimates are not pooled across the two studies.", "",
        f'Each of four measured periods has a minimum of {summary["period_seconds"]:g} seconds and follows a {summary["warmup_seconds"]:g}-second warmup. Whole bursts can overrun the minimum. Wall and CUDA throughput each use the median of the backend\'s two actual period rates. Warmups retain separate rows. Every window exports exact inner and wrapper counter boundaries, durations and the outer-minus-inner differences. Process CPU includes other process threads and can exceed elapsed wall time. Outer-minus-inner differences describe the recorded scopes and do not isolate a causal profiler cost.', "",
        "| Shape | Backend | Complete seed sets | Median D/A CPU/row | Median wall ratio | Median CUDA ratio | Joint passes | Outcome |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for screen in summary["primary_screen"]:
        for backend in screen["backends"]:
            lines.append(
                f'| {screen["rows"]}×{screen["width"]}, selected R{screen["selected_replays"]} | {backend["backend_label"]} | '
                f'{backend["complete_seed_sets"]}/{backend["expected_seed_sets"]} | {number(backend["median_cpu_per_row_ratio"])} | '
                f'{number(backend["median_wall_rate_ratio"])} | {number(backend["median_cuda_rate_ratio"])} | '
                f'{backend["joint_passes"]}/{backend["complete_seed_sets"]} | {backend["outcome"]} |'
            )
    lines.extend([
        "", "[Every seed/backend ratio and criterion](primary.csv) · [Absolute four-arm rates and CPU accounting](arm-rates.csv) · [Both backend orders](orders.csv)", "",
        "## Secondary factorial contrast and chronology", "",
        "For each seed/backend, Y is whole-inner-window thread CPU ns per normalized row. The descriptive interaction is I = (Y_D − Y_C) − (Y_B − Y_A). All four Y values and both blocking-minus-spin differences remain in the table. The contrast can have either sign. It describes these recorded arm outcomes and does not identify an internal driver, scheduler or queueing cause.", "",
        "The paired primary table retains each arm's remote start/finish timestamps and measurement-controller identity, A/D absolute start gap and the four-arm start span. Starts precede setup and numerical validation. Williams order and seed pairing retain temporal variation. Missing arms stay explicit and no registered seed is dropped or replaced.", "",
        "[Per-seed factorial contrasts](factorial.csv) · [Whole-window counters and cgroup observations](windows.csv) · [Measured periods, work, overrun and NVML coverage](periods.csv)", "",
        "## Source, qualification and resources", "",
        "Each arm has a fresh qualification with its actual R. The graph-check probe records the originally requested replay count, executed R, streams, normalized work and post-graph numerical-check hash. End-event records describe Python constructor requests. The scientific outcomes measure the behavior under those requests and do not claim a CUDA flag getter result. All arms require the same native window-only profile, immutable inputs, captured binary identities and numerical gate.", "",
        "[Replay and CPU-scope contracts](replay-contracts.csv) · [Actual-R qualification probes](qualification-probes.csv) · [Event constructor requests](event-requests.csv)", "",
        "This is a controlled synthetic workload on one H100 and one software stack. Seeds provide fresh inputs within the same device/session context. No statistical confidence interval or independent-device sample claim is made. Wall and CUDA-event durations have distinct recorded scopes.", "",
    ])
    resources = summary["resources"]
    lines.extend([
        f'{resources["periods"]} measured periods cover {resources["period_wall_minutes"]:.2f} wall minutes and {resources["cuda_minutes"]:.2f} coordinated CUDA-event minutes. Remote checkpoint intervals cover {resources["checkpoint_wall_minutes"]:.2f} minutes.', "",
        f'Whole-inner-window thread/process CPU totals are {resources["whole_window_thread_cpu_seconds"]:.3f}/{resources["whole_window_process_cpu_seconds"]:.3f} seconds. Wrapper thread/process totals are {resources["wrapper_thread_cpu_seconds"]:.3f}/{resources["wrapper_process_cpu_seconds"]:.3f} seconds.', "",
        f'{resources["in_period_samples"]} in-period NVML observations have median GPU activity {number(resources["median_gpu_busy_pct"])}%, median power {number(resources["median_power_w"])} W and peak VRAM {number(resources["peak_period_vram_mib"])} MiB. Per-field counts and boundary-inclusive query gaps remain in the summary and period table.', "",
        f'{summary["sensor_slots"]["sampled"]}/{summary["sensor_slots"]["scheduled"]} scheduled NVML slots were sampled and {summary["sensor_slots"]["missed"]} were missed. Original errors and absent values remain in raw JSON. {len(summary["missing_units"])} registered units are uncompleted or unsuccessful.', "",
        "[Registered protocol](../../experiments/wait-replay-factorial/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units and source identities](units.csv) · [Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)", "",
        "Rebuild with python3 experiments/wait-replay-factorial/report.py, add --closed at collection close, and use --verify to reconstruct every export byte for byte. Native audit requires final registered selection and a formal source pin. It validates current source identity, actual-R work/probes, constructor requests, numerical gates, immutable inputs/captured binaries, backend pairing, window envelope containment, fresh-seed independence, receipts and frozen checkpoint chronology/non-overlap. Raw receipt history and every imported local validator source are included in the SHA inventory.", "",
    ])
    return "\n".join(lines).encode()


COMMON = ["key", "arm", "rows", "width", "seed"]
WORK_FIELDS = [
    "replays_per_stream", "cuda_graph_launches", "graph_launches_per_row", "host_synchronize_calls",
    "synchronize_calls_per_row", "control_event_records", "control_event_records_per_row",
    "stream_completion_event_records", "stream_completion_event_records_per_row",
]
TABLE_FIELDS = {
    "units.csv": [*COMMON, "status", "started_utc", "finished_utc", "sha256", "producing_attempt", "closing_attempt", "compute_processes_before", "compute_processes_after", "campaign_revision", "controller_manifest_sha256", "closing_origin"],
    "arm-rates.csv": [*COMMON, "backend", "backend_label", "requested_wait_policy", "primary_cpu_scope", "normalized_rows", "measured_bursts", *WORK_FIELDS, *CPU_FIELDS, "thread_cpu_seconds_per_row", "process_cpu_seconds_per_row", "wrapper_thread_cpu_seconds_per_row", "wrapper_process_cpu_seconds_per_row", "outside_inner_thread_cpu_seconds_per_row", "outside_inner_process_cpu_seconds_per_row", "wall_rows_s", "cuda_rows_s", "wall_seconds", "cuda_seconds", "started_utc", "finished_utc", "campaign_revision", "controller_manifest_sha256"],
    "primary.csv": ["rows", "width", "seed", "backend", "backend_label", "reference_arm", "candidate_arm", "complete_arm_set", "complete_primary_pair", *(arm + "_" + field for arm in ARMS for field in ARM_VALUE_FIELDS), "A_D_start_gap_seconds", "four_arm_start_span_seconds", "cpu_per_row_ratio", "wall_rate_ratio", "cuda_rate_ratio", "evaluable", "cpu_criterion_passed", "wall_criterion_passed", "cuda_criterion_passed", "operational_screen_passed"],
    "factorial.csv": ["rows", "width", "seed", "backend", "backend_label", "complete_arm_set", *(arm + "_thread_cpu_ns_per_row" for arm in ARMS), "blocking_minus_spin_R32_ns_per_row", "blocking_minus_spin_selected_R_ns_per_row", "interaction_ns_per_row"],
    "orders.csv": [*COMMON, "round", "first", "second", "split_rows_s", "split_cuda_rows_s", "split_thread_cpu_seconds_per_row", "fused_rows_s", "fused_cuda_rows_s", "fused_thread_cpu_seconds_per_row", "wall_gain_pct", "cuda_gain_pct"],
    "windows.csv": [*COMMON, "sequence", "kind", "backend", "round", "position", "minimum_seconds", "origin_perf_counter_s", "start_s", "end_s", "wall_seconds", "cuda_seconds", "normalized_rows", "bursts", "overrun_seconds", "native_burst_before", "native_burst_after", "cgroup_before", "cgroup_after", *("inner_" + field for field in CLOCK_FIELDS), *("wrapper_" + field for field in CLOCK_FIELDS), *CPU_FIELDS],
    "periods.csv": [*COMMON, "round", "position", "backend", "started_utc", "finished_utc", "minimum_seconds", "overrun_seconds", "wall_seconds", "cuda_seconds", "normalized_rows", "bursts", *WORK_FIELDS, "in_period_samples", "maximum_query_gap_s", *CPU_FIELDS],
    "device-samples.csv": [*COMMON, "utc", "slot", "block", "in_period", *SENSOR_FIELDS],
    "event-requests.csv": [*COMMON, "request", "requested_wait_policy", "enable_timing", "blocking", "interprocess"],
    "replay-contracts.csv": [*COMMON, "strategy", "replays_per_stream_per_burst", "streams", "pairs_per_graph", "cuda_graph_launches_per_burst", "normalized_rows_per_burst", "control_event_records_per_burst", "stream_completion_event_records_per_burst", "host_synchronize_calls_per_burst", "requested_wait_policy", "measured_period_seconds", "warmup_seconds", "observation_profile", "primary_cpu_scope", "secondary_cpu_scope", "native_functions", "configuration_sha256"],
    "qualification-probes.csv": [*COMMON, "backend", "requested_replays", "executed_replays", "streams", "normalized_rows", "cuda_ms", "post_graph_checks_sha256"],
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
          "timing units", summary["complete_arm_sets"], "complete four-arm sets", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", action="store_true")
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    build(closed=options.closed, verify=options.verify)
