"""Arm configuration, scoped workload parameters and whole-window CPU accounting."""
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import math
import re
import time


INNER_SCOPE = "historical_collect_window"
OUTER_SCOPE = "diagnostic_collect_window"


PRIOR_CAMPAIGN = "9a50b122c4c4103add0bb058f26e3814b30c383f"
PRIOR_SHAPES = ((1536, 4096), (3328, 4096))
PRIOR_SEEDS = (6301, 6302, 6303)
PRIOR_BACKENDS = ("triton_two_kernel_add_8192", "triton_8warps_out_of_place")
PRIOR_CONTROLLER = {'experiments/replay-strategy/PLAN.md': '1ef35d6892adc1bf4e2f7d471ed42619de1072383bc750ab7902d639eb28e179', 'experiments/replay-strategy/campaign.py': '0e493543a9569bbccf0c190e4f8f22372e4e370eff3f480535cb2fbafd3b9a3f', 'experiments/replay-strategy/plan.json': '9fd6d7421299746ebf298f245d0df97d2f63417cb6eb59b1d45931cdc8e01f91', 'experiments/replay-strategy/remote.py': '53241a2b791df524b157d011289e35ce6af27d4d6120acaae7d593a831be7db6', 'experiments/replay-strategy/replay_contract.py': '45c0fb5cf50c4069f42c874cf22e216cfeddc3cb66718611b60bc267e7877815', 'experiments/replay-strategy/unit.py': '668bfd7d071f1791c95af6506f0e9daf1f56ab697f10c642c37ebfe2e7817dd7'}


def require_registered(plan):
    if plan.get("registered") is not True:
        raise ValueError("Draft factorial study has registered=false")
    selection = plan["selection"]
    if selection["state"] != "final":
        raise ValueError("Factorial candidate selection is provisional")
    for field, size in (("reviewed_source_revision", 40), ("reviewed_summary_sha256", 64),
                        ("reviewed_primary_sha256", 64)):
        value = selection.get(field)
        if not isinstance(value, str) or re.fullmatch(f"[a-f0-9]{{{size}}}", value) is None:
            raise ValueError("Invalid selection review provenance: " + field)
    if selection.get("source_study") != "replay-strategy-20261201":
        raise ValueError("Unknown selection source study")
    shapes = plan["shapes"]
    if (not isinstance(shapes, list) or any(shape not in [list(v) for v in PRIOR_SHAPES] for shape in shapes)
            or len({tuple(shape) for shape in shapes}) != len(shapes)):
        raise ValueError("Unknown or duplicate selected shape")
    selected = selection["selected_replays"]
    expected_keys = {f"r{rows}-w{width}" for rows, width in shapes}
    if (not isinstance(selected, dict) or set(selected) != expected_keys
            or any(type(value) is not int or value not in (1, 8) for value in selected.values())):
        raise ValueError("Selected replay counts or shapes differ")


def verify_queue(plan):
    """Check complete finite coverage and each declared per-shape Williams order."""
    modes = ["A", "B", "C", "D"]
    seeds = [6401, 6402, 6403, 6404]
    if (plan.get("modes") != modes or set(plan.get("arms", {})) != set(modes)
            or plan.get("qualification_seed") != 6400 or plan.get("timing_seeds") != seeds):
        raise ValueError("Queue arms or fresh qualification/timing seeds differ")
    if plan.get("optional") != []:
        raise ValueError("Optional factorial jobs are not declared")
    shapes = plan.get("shapes")
    if (not isinstance(shapes, list) or any(shape not in [list(v) for v in PRIOR_SHAPES] for shape in shapes)
            or len({tuple(shape) for shape in shapes}) != len(shapes)):
        raise ValueError("Queue shapes are unknown or duplicated")
    rows = plan.get("williams_rows")
    if (not isinstance(rows, list) or len(rows) != 4
            or any(not isinstance(row, list) or sorted(row) != modes for row in rows)
            or any(sorted(row.index(mode) for row in rows) != list(range(4)) for mode in modes)):
        raise ValueError("Declared Williams rows do not balance all four arm positions")
    adjacent = [(left, right) for row in rows for left, right in zip(row, row[1:])]
    if len(set(adjacent)) != 12:
        raise ValueError("Declared Williams rows do not balance arm predecessors")
    primary = plan.get("primary")
    if (not isinstance(primary, list) or any(not isinstance(job, list) or len(job) != 4
            or not isinstance(job[0], str) or any(type(value) is not int for value in job[1:])
            for job in primary)):
        raise ValueError("Malformed primary job key")
    observed = [tuple(job) for job in primary]
    expected = {(mode, count, width, seed) for count, width in shapes for mode in modes for seed in seeds}
    if len(observed) != len(expected) or len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Primary queue has missing, duplicate or unknown job keys")
    for count, width in shapes:
        for index, seed in enumerate(seeds):
            order = [mode for mode, row_count, downstream, job_seed in observed
                     if (row_count, downstream, job_seed) == (count, width, seed)]
            if order != rows[index]:
                raise ValueError("Primary queue differs from declared per-shape Williams order")
    qualified = [(mode, count, width, 6400) for count, width in shapes for mode in modes]
    queue = qualified + observed
    if len(queue) != len(shapes) * 20 or len(set(queue)) != len(queue):
        raise ValueError("Qualification and timing queue coverage differs")
    return queue


def verify_selection_evidence(plan, prior_summary_bytes, prior_primary_bytes, prior_pin_bytes=None):
    """Validate already-audited prior exports without importing its controller.

    The caller binds these exact bytes to reviewed_source_revision's Git blobs.
    This pure check binds the two export hashes and recomputes selection from the
    full prior matrix. It does not replace the prior reporter's raw-data audit.
    """
    require_registered(plan)
    selection = plan["selection"]
    for payload, field in ((prior_summary_bytes, "reviewed_summary_sha256"),
                           (prior_primary_bytes, "reviewed_primary_sha256")):
        if hashlib.sha256(payload).hexdigest() != selection[field]:
            raise ValueError("Selection evidence hash differs: " + field)
    summary = json.loads(prior_summary_bytes)
    if (summary["campaign_revision"] != PRIOR_CAMPAIGN
            or summary["historical_revision"] != plan["historical_revision"]
            or summary["controller_sha256"] != PRIOR_CONTROLLER
            or summary["observed_controller_counts"] != {PRIOR_CAMPAIGN: 24}):
        raise ValueError("Prior replay controller identity differs")
    if prior_pin_bytes is not None:
        pin = json.loads(prior_pin_bytes)
        if pin != {"campaign_revision": PRIOR_CAMPAIGN, "controller": PRIOR_CONTROLLER}:
            raise ValueError("Prior replay source pin differs")
    expected_counts = dict(closed_units=24, qualification_units=6, registered_qualification_units=6,
        timing_units=18, registered_timing_units=18, complete_candidate_pairs=12,
        registered_candidate_pairs=12, complete_strategy_sets=6, registered_strategy_sets=6,
        matched_backend_pairs=24, qualification_replay_probes=18)
    if (summary["state"] != "complete" or summary["missing_units"] or summary["failed_units"]
            or any(type(summary.get(field)) is not int or summary[field] != value
                   for field, value in expected_counts.items())):
        raise ValueError("Prior replay matrix is incomplete")
    if (summary["cpu_per_row_ratio_ceiling"] != 0.50 or summary["wall_rate_ratio_floor"] != 0.99
            or summary["cuda_rate_ratio_floor"] != 0.99
            or summary["replay_counts"] != {"r1": 1, "r8": 8, "r32": 32}):
        raise ValueError("Prior replay thresholds or strategies differ")
    primary = list(csv.DictReader(io.StringIO(prior_primary_bytes.decode("utf-8"))))
    expected_keys = {(rows, width, seed, backend, strategy)
        for rows, width in PRIOR_SHAPES for seed in PRIOR_SEEDS for backend in PRIOR_BACKENDS
        for strategy in ("r1", "r8")}
    observed, passes = set(), {}
    for item in primary:
        key = (int(item["rows"]), int(item["width"]), int(item["seed"]),
               item["backend"], item["candidate_strategy"])
        if key not in expected_keys or key in observed:
            raise ValueError("Prior primary grid contains unknown or duplicate rows")
        observed.add(key)
        if (item["reference_strategy"] != "r32" or item["complete_strategy_pair"] != "True"
                or item["evaluable"] != "True"
                or item["reference_campaign_revision"] != PRIOR_CAMPAIGN
                or item["candidate_campaign_revision"] != PRIOR_CAMPAIGN
                or int(item["reference_replays_per_stream"]) != 32
                or int(item["candidate_replays_per_stream"]) != int(key[-1][1:])):
            raise ValueError("Prior primary row is incomplete or has another producer")
        ratios = [float(item[field]) for field in ("cpu_per_row_ratio", "wall_rate_ratio", "cuda_rate_ratio")]
        if any(not math.isfinite(value) or value < 0 for value in ratios) or any(value <= 0 for value in ratios[1:]):
            raise ValueError("Prior primary ratio is not finite and evaluable")
        for ratio, field in zip(ratios, ("thread_cpu_seconds_per_row", "wall_rows_s", "cuda_rows_s"), strict=True):
            reference, candidate = float(item["reference_" + field]), float(item["candidate_" + field])
            if (not math.isfinite(reference) or not math.isfinite(candidate) or reference <= 0 or candidate < 0
                    or not math.isclose(ratio, candidate / reference, rel_tol=1e-12, abs_tol=1e-15)):
                raise ValueError("Prior primary ratio differs from its measured values")
        flags = (ratios[0] <= 0.50, ratios[1] >= 0.99, ratios[2] >= 0.99)
        if any(item[field] != str(value) for field, value in zip(
                ("cpu_criterion_passed", "wall_criterion_passed", "cuda_criterion_passed"), flags, strict=True)):
            raise ValueError("Prior primary threshold decision differs")
        passed = all(flags)
        if item["operational_screen_passed"] != str(passed):
            raise ValueError("Prior primary joint decision differs")
        passes[key] = passed
    if observed != expected_keys or len(primary) != 24:
        raise ValueError("Prior primary grid is incomplete")
    selected = {}
    for rows, width in PRIOR_SHAPES:
        for strategy in ("r8", "r1"):
            if all(passes[rows, width, seed, backend, strategy]
                   for seed in PRIOR_SEEDS for backend in PRIOR_BACKENDS):
                selected[f"r{rows}-w{width}"] = int(strategy[1:])
                break
    shapes = [list(shape) for shape in PRIOR_SHAPES if f"r{shape[0]}-w{shape[1]}" in selected]
    if selection["selected_replays"] != selected or plan["shapes"] != shapes:
        raise ValueError("Final selection differs from largest passing replay count per shape")
    return selected


def configuration(plan, arm, rows, width):
    selected = plan["selection"]["selected_replays"][f"r{rows}-w{width}"]
    definition = plan["arms"][arm]
    replays = selected if definition["replays"] == "selected" else definition["replays"]
    graphs = plan["streams"] * replays
    return {
        "arm": arm,
        "wait_policy": definition["wait_policy"],
        "end_event_constructor": {
            "enable_timing": True, "blocking": definition["wait_policy"] == "blocking", "interprocess": False,
        },
        "replay_contract": {
            "strategy": f"r{replays}", "replays_per_stream_per_burst": replays,
            "streams": plan["streams"], "pairs_per_graph": plan["pairs_per_graph"],
            "cuda_graph_launches_per_burst": graphs,
            "normalized_rows_per_burst": graphs * plan["pairs_per_graph"] * rows,
            "control_event_records_per_burst": 2,
            "stream_completion_event_records_per_burst": plan["streams"],
            "host_synchronize_calls_per_burst": 1,
        },
        "measured_period_seconds": plan["period_seconds"],
        "warmup_seconds": plan["warmup_seconds"],
        "primary_cpu_scope": {
            "name": INNER_SCOPE,
            "thread_clock": "thread_time_ns",
            "boundaries": "before_call_to_after_return",
            "burst_instrumentation_included": False,
            "cgroup_io_included": False,
            "outer_diagnostic_metadata_included": False,
        },
        "secondary_cpu_scope": OUTER_SCOPE,
        "observation_profile": "window_only",
        "burst_cpu": None, "burst_stages": None,
        "native_functions": {
            "revision": plan["historical_revision"],
            "path": "experiments/rmsnorm-residual/vllm/sustained_run.py",
            "burst": "Replay.burst", "collector": "collect_window",
            "burst_callable_identity_checked_per_window": True,
        },
    }


@contextmanager
def runtime(configuration, design, *modules):
    replays = configuration["replay_contract"]["replays_per_stream_per_burst"]
    if replays not in (1, 8, 32):
        raise ValueError("Unregistered replay count")
    previous = {module: module.BURST_REPLAYS for module in modules}
    old_period = design.PERIOD
    try:
        design.PERIOD = configuration["measured_period_seconds"]
        for module in previous:
            module.BURST_REPLAYS = replays
        yield
    finally:
        design.PERIOD = old_period
        for module, value in previous.items():
            module.BURST_REPLAYS = value


def cpu_start():
    wall = time.perf_counter_ns()
    thread = time.thread_time_ns()
    process = time.process_time_ns()
    return dict(wall_start_ns=wall, thread_cpu_start_ns=thread, process_cpu_start_ns=process)


def cpu_finish(before, scope, kind):
    process = time.process_time_ns()
    thread = time.thread_time_ns()
    wall = time.perf_counter_ns()
    return {
        **before, "scope": scope, "kind": kind,
        "wall_end_ns": wall, "thread_cpu_end_ns": thread, "process_cpu_end_ns": process,
        "wall_ns": wall - before["wall_start_ns"],
        "thread_cpu_ns": thread - before["thread_cpu_start_ns"],
        "process_cpu_ns": process - before["process_cpu_start_ns"],
    }


def verify_envelopes(window, scientific, kind):
    if any(name not in window or name not in scientific
           for name in ("cpu_envelope", "wrapper_cpu_envelope")):
        raise ValueError("Missing CPU envelope")
    inner, outer = window["cpu_envelope"], window["wrapper_cpu_envelope"]
    if (inner != scientific["cpu_envelope"] or outer != scientific["wrapper_cpu_envelope"]
            or inner["scope"] != INNER_SCOPE or outer["scope"] != OUTER_SCOPE
            or inner["kind"] != kind or outer["kind"] != kind):
        raise ValueError("CPU envelope scope or payload differs")
    for envelope in (inner, outer):
        for clock, duration in (("wall", "wall_ns"), ("thread_cpu", "thread_cpu_ns"),
                                ("process_cpu", "process_cpu_ns")):
            start, end = envelope[clock + "_start_ns"], envelope[clock + "_end_ns"]
            if (type(start) is not int or type(end) is not int or type(envelope[duration]) is not int or start > end
                    or envelope[duration] != end - start):
                raise ValueError("Invalid CPU envelope counters")
    for clock in ("wall", "thread_cpu", "process_cpu"):
        if not (outer[clock + "_start_ns"] <= inner[clock + "_start_ns"]
                <= inner[clock + "_end_ns"] <= outer[clock + "_end_ns"]):
            raise ValueError("Outer CPU envelope does not contain inner")
    start = (window["origin_perf_counter_s"] + scientific["start_s"]) * 1e9
    end = (window["origin_perf_counter_s"] + scientific["end_s"]) * 1e9
    if inner["wall_start_ns"] > start + 1000 or inner["wall_end_ns"] < end - 1000:
        raise ValueError("Inner CPU envelope does not contain scientific window")
    for burst in scientific["bursts"]:
        start = (window["origin_perf_counter_s"] + burst["start_s"]) * 1e9
        end = (window["origin_perf_counter_s"] + burst["end_s"]) * 1e9
        if inner["wall_start_ns"] > start + 1000 or inner["wall_end_ns"] < end - 1000:
            raise ValueError("Inner CPU envelope does not contain scientific burst")
