"""Frozen protocol for the three-backend RMSNorm study."""
import math
import statistics

import design

BACKENDS = ("qualified_cpp", "four_physical", "two_physical")
POOLS = (1, 64, 1152)
ROWS, FULL_ROWS, WIDTH, ELEMENT_BYTES = 2048, 2048, 4096, 2
GUARD_ROWS = 1
FULL_TENSOR_BYTES = FULL_ROWS * WIDTH * ELEMENT_BYTES
POOL_BYTES = {pool: pool * FULL_TENSOR_BYTES for pool in POOLS}
EXPECTED_TENSORS = 4
EXPECTED_PERSISTENT_BYTES = EXPECTED_TENSORS * POOL_BYTES[1152]
MINIMUM_FREE_BYTES = 4 * (1 << 30)
PILOT_WORK_SECONDS, PILOT_WALL_LIMIT_SECONDS = 30.0, 90.0


def validate_plan(plan):
    """Validate the exact workload and order while preserving the registration gate."""
    return design.validate(plan)


def require_execution_blocked(plan):
    """Retain a fail-closed check for unregistered or incomplete plans."""
    validate_plan(plan)
    if plan.get("registered") is not True:
        raise RuntimeError("Unregistered prospective prototype: execution is blocked")
    return plan


def validate_output_roles(layout):
    """Check CPU-described graph output addresses and their role separation.

    `timed` maps every backend to the two full-output address/capacity pairs
    observed in that backend's captured graph. `reference` describes the two
    untimed full-output tensors. Actual graph pointer capture is still needed.
    """
    if not isinstance(layout, dict) or set(layout) != {"timed", "reference"}:
        raise ValueError("Output layout must contain timed and reference roles")
    timed, reference = layout["timed"], layout["reference"]
    if not isinstance(timed, dict) or set(timed) != set(BACKENDS):
        raise ValueError("Every timed backend must bind the common output pair")

    def pair(value, label):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(label + " must contain exactly two full output tensors")
        out = []
        for tensor in value:
            if (not isinstance(tensor, dict) or set(tensor) != {"address", "capacity_bytes"}
                    or type(tensor["address"]) is not int or tensor["address"] <= 0
                    or type(tensor["capacity_bytes"]) is not int
                    or tensor["capacity_bytes"] != POOL_BYTES[1152]):
                raise ValueError(label + " has an invalid full-output address/capacity")
            out.append((tensor["address"], tensor["capacity_bytes"]))
        if out[0][0] == out[1][0]:
            raise ValueError(label + " output tensors alias each other")
        return tuple(out)

    reference_pair = pair(reference, "Reference")
    timed_pairs = {name: pair(timed[name], "Timed " + name) for name in BACKENDS}
    shared = timed_pairs[BACKENDS[0]]
    if any(timed_pairs[name] != shared for name in BACKENDS[1:]):
        raise ValueError("All timed graphs must use the identical ordered output addresses")
    if set(shared).intersection(reference_pair):
        raise ValueError("Timed treatment outputs must be disjoint from untimed reference")
    if len(set(shared + reference_pair)) != EXPECTED_TENSORS:
        raise ValueError("Four distinct full output tensors are required")
    ranges = sorted((address, address + capacity) for address, capacity in shared + reference_pair)
    if any(right_start < left_end for (_, left_end), (right_start, _) in zip(ranges, ranges[1:])):
        raise ValueError("Full output tensor address ranges overlap")
    return {"timed": shared, "reference": reference_pair,
            "persistent_bytes": EXPECTED_PERSISTENT_BYTES}


def derive_pilot_work(conditions):
    """Freeze one work count from nine five-sample R8 conditions.

    A condition record has `backend`, `pool`, and five positive finite
    `cuda_seconds` and `wall_seconds` values. All wall medians are bounded by
    the 90-second projection using the one globally derived burst count.
    """
    expected = {(backend, pool) for backend in BACKENDS for pool in POOLS}
    if not isinstance(conditions, (list, tuple)) or len(conditions) != 9:
        raise ValueError("Pilot requires exactly nine backend/pool conditions")
    by_condition = {}
    for row in conditions:
        if not isinstance(row, dict) or set(row) != {"backend", "pool", "cuda_seconds", "wall_seconds"}:
            raise ValueError("Malformed pilot condition")
        key = (row["backend"], row["pool"])
        if key not in expected or key in by_condition:
            raise ValueError("Pilot conditions must cover each backend/pool once")
        samples = {}
        for clock in ("cuda_seconds", "wall_seconds"):
            values = row[clock]
            if not isinstance(values, (list, tuple)) or len(values) != 5:
                raise ValueError("Each pilot condition requires five R8 samples per clock")
            if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("Pilot samples must be finite positive seconds")
            samples[clock] = statistics.median(values)
        by_condition[key] = samples
    if set(by_condition) != expected:
        raise ValueError("Pilot condition matrix is incomplete")
    bursts = math.ceil(PILOT_WORK_SECONDS / min(v["cuda_seconds"] for v in by_condition.values()))
    projected_wall = bursts * max(v["wall_seconds"] for v in by_condition.values())
    if projected_wall > PILOT_WALL_LIMIT_SECONDS:
        raise ValueError("Projected maximum pilot wall time exceeds 90 seconds")
    median_rows = [
        {"backend": backend, "pool": pool,
         "cuda_median_seconds": by_condition[(backend, pool)]["cuda_seconds"],
         "wall_median_seconds": by_condition[(backend, pool)]["wall_seconds"]}
        for backend in BACKENDS for pool in POOLS
    ]
    return {"burst_count": bursts, "projected_max_wall_seconds": projected_wall,
            "condition_medians": median_rows}


def validate_period_proof(proof, output_layout):
    """Validate the fields a real per-period proof must report, structurally."""
    layout = validate_output_roles(output_layout)
    if not isinstance(proof, dict) or set(proof) != {"backend_checks", "headroom_bytes", "source_hashes_stable",
                                                        "pointers_stable", "aliases_valid", "graph_output_addresses",
                                                        "telemetry", "period_start", "period_end"}:
        raise ValueError("Period proof is incomplete")
    if (type(proof["headroom_bytes"]) is not int or proof["headroom_bytes"] < MINIMUM_FREE_BYTES
            or proof["source_hashes_stable"] is not True or proof["pointers_stable"] is not True
            or proof["aliases_valid"] is not True):
        raise ValueError("Period source/pointer/alias/headroom proof failed")
    checks = proof["backend_checks"]
    if not isinstance(checks, dict) or set(checks) != set(BACKENDS):
        raise ValueError("Each implementation requires its own numerical validation")
    for name in BACKENDS:
        check = checks[name]
        required = {"full_rows_compared", "comparison_target", "mismatches", "tail_preserved",
                    "guard_rows_per_output_checked", "guard_output_buffers_checked",
                    "guard_slots_checked", "guard_mismatches", "active_prefix_reset",
                    "validated_before", "validated_after"}
        if (not isinstance(check, dict) or set(check) != required or check["full_rows_compared"] != FULL_ROWS
                or check["comparison_target"] != "untimed_qualified_cpp_reference"
                or type(check["mismatches"]) is not int or check["mismatches"] != 0
                or check["tail_preserved"] is not True
                or check["guard_rows_per_output_checked"] != GUARD_ROWS
                or check["guard_output_buffers_checked"] != 4
                or check["guard_slots_checked"] != max(POOLS)
                or check["guard_mismatches"] != 0 or check["active_prefix_reset"] is not True
                or check["validated_before"] is not True
                or check["validated_after"] is not True):
            raise ValueError("Full-output/tail validation failed for " + name)
    graph = proof["graph_output_addresses"]
    if graph != {"timed": layout["timed"], "reference": layout["reference"]}:
        raise ValueError("Observed graph addresses differ from the reviewed common-output layout")
    return telemetry_complete(proof["telemetry"], proof["period_start"], proof["period_end"])


def telemetry_complete(telemetry, start, end):
    """Preserve the original full-memory one-second sampler/coverage rule."""
    if (not isinstance(telemetry, dict) or telemetry.get("status") != "recorded"
            or telemetry.get("interval_seconds") != 1 or telemetry.get("coverage_complete") is not True
            or type(telemetry.get("sample_count")) is not int):
        return False
    samples = telemetry.get("samples")
    if not isinstance(samples, list) or not samples or telemetry["sample_count"] != len(samples):
        return False
    if (type(start) not in (int, float) or type(end) not in (int, float)
            or not math.isfinite(start) or not math.isfinite(end) or end <= start):
        return False
    times = []
    for row in samples:
        if not isinstance(row, dict) or row.get("status") != "valid":
            return False
        timestamp = row.get("monotonic_seconds")
        fields = (row.get("utilization_percent"), row.get("power_watts"),
                  row.get("memory_used_bytes"), row.get("temperature_c"))
        if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in fields)
                or fields[0] > 100):
            return False
        times.append(timestamp)
    return (times == sorted(times) and start <= times[0] and times[-1] <= end
            and times[0] - start <= 1.5 and end - times[-1] <= 1.5
            and all(right - left <= 1.5 for left, right in zip(times, times[1:])))


def summarize_rates(periods):
    """Return descriptive matched throughput ratios from two periods/backend.

    Input rows carry seed, pool, backend, wall_seconds and cuda_seconds, each
    covering the same frozen replay count. Periods are technical repeats.
    """
    if not isinstance(periods, (list, tuple)):
        raise ValueError("Period records must be a sequence")
    grouped, frozen_work_count = {}, None
    for row in periods:
        if not isinstance(row, dict):
            raise ValueError("Malformed period")
        key = (row.get("seed"), row.get("pool"), row.get("backend"), row.get("period_index"))
        if (key in grouped or key[0] not in range(9701, 9719) or key[1] not in POOLS or key[2] not in BACKENDS
                or type(key[3]) is not int or key[3] not in range(6)):
            raise ValueError("Unexpected or duplicate period unit/backend")
        work = row.get("work_count")
        if type(work) is not int or work <= 0:
            raise ValueError("Period work count is invalid")
        if frozen_work_count is None:
            frozen_work_count = work
        elif work != frozen_work_count:
            raise ValueError("Period work count differs from the single pilot-frozen count")
        rates = {}
        for clock in ("wall_seconds", "cuda_seconds"):
            seconds = row.get(clock)
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Period clock must be finite positive seconds")
            rates[clock.removesuffix("_seconds")] = work / seconds
        grouped[key] = rates
    expected_n = len(range(9701, 9719)) * len(POOLS) * 6
    if len(grouped) != expected_n:
        raise ValueError("Expected six actual period records per registered seed/pool")
    plan = design.load()
    for seed in range(9701, 9719):
        for pool in POOLS:
            expected_order = plan["timing"]["orders"][str(seed)]["backends_by_pool"][str(pool)]
            for period, backend in enumerate(expected_order):
                if (seed, pool, backend, period) not in grouped:
                    raise ValueError("Period backend order differs from the frozen design")
    result = {}
    for pool in POOLS:
        result[pool] = {}
        for seed in range(9701, 9719):
            medians = {}
            for backend in BACKENDS:
                rows = [value for (s, p, b, _), value in grouped.items()
                        if (s, p, b) == (seed, pool, backend)]
                if len(rows) != 2:
                    raise ValueError("Each backend requires two actual period rates")
                medians[backend] = {clock: statistics.median(r[clock] for r in rows)
                                    for clock in ("wall", "cuda")}
            result[pool][seed] = {
                "rates": medians,
                "ratios": {name: {clock: medians["four_physical"][clock] / medians[name][clock]
                                  for clock in ("wall", "cuda")}
                           for name in ("two_physical", "qualified_cpp")},
                "two_vs_cpp_ratio": {clock: medians["two_physical"][clock] / medians["qualified_cpp"][clock]
                                     for clock in ("wall", "cuda")},
            }
    return result


def component_decision(per_seed_summary, baseline):
    """All-registered-seeds/both-clock 5% component decision, separate from memory composite."""
    if baseline not in ("two_physical", "qualified_cpp"):
        raise ValueError("Unsupported comparison baseline")
    if not isinstance(per_seed_summary, dict) or set(per_seed_summary) != set(range(9701, 9719)):
        raise ValueError("Decision requires every registered matched input")
    for seed in range(9701, 9719):
        ratios = per_seed_summary[seed]
        if not isinstance(ratios, dict) or set(ratios) != {"wall", "cuda"}:
            raise ValueError("Each matched input requires wall and CUDA ratios")
        if any(type(ratios[clock]) not in (int, float) or not math.isfinite(ratios[clock])
               or ratios[clock] <= 0 for clock in ("wall", "cuda")):
            raise ValueError("Ratios must be finite positive values")
    return all(per_seed_summary[seed][clock] >= 1.05
               for seed in range(9701, 9719) for clock in ("wall", "cuda"))


def validate_component_disagreement(pool_result):
    """Preserve distinct four/two pass and four/C fail predicates."""
    comparisons = {}
    for baseline in ("two_physical", "qualified_cpp"):
        ratios = {seed: pool_result[seed]["ratios"][baseline] for seed in range(9701, 9719)}
        comparisons[baseline] = component_decision(ratios, baseline)
    return comparisons == {"two_physical": True, "qualified_cpp": False}


def pool_decisions(pool_result, full_memory):
    """Separate denominator-specific components from the common full-memory gate.

    `full_memory_coverage` is the original whole-triplet boolean: all registered
    periods for that input/pool satisfy the original full-memory criterion.
    """
    components = {}
    for baseline in ("two_physical", "qualified_cpp"):
        ratios = {seed: pool_result[seed]["ratios"][baseline] for seed in range(9701, 9719)}
        components[baseline] = component_decision(ratios, baseline)
    if not isinstance(full_memory, dict) or set(full_memory) != set(range(9701, 9719)):
        raise ValueError("Composite assessment requires all 18 fresh per-input full-memory records")
    required = ("exact", "headroom", "full_memory_coverage")
    if any(not isinstance(full_memory[seed], dict) or set(full_memory[seed]) != set(required)
           for seed in range(9701, 9719)):
        raise ValueError("Full-memory composite evidence fields are incomplete")
    complete = all(all(full_memory[seed][name] is True for name in required)
                   for seed in range(9701, 9719))
    return {"four_vs_two_performance_component": components["two_physical"],
            "four_vs_cpp_performance_component": components["qualified_cpp"],
            "component_disagreement": components["two_physical"] and not components["qualified_cpp"],
            "full_memory_coverage_complete": all(full_memory[seed]["full_memory_coverage"] is True
                                                  for seed in range(9701, 9719)),
            "four_vs_two_full_memory_composite_eligible": complete and components["two_physical"],
            "four_vs_cpp_full_memory_composite_eligible": complete and components["qualified_cpp"]}
