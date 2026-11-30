"""Audit same-input cross-day repeats and export paired comparisons on CPU."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import statistics
import sys

import campaign as c
from sustained_sensors import FIELDS as SENSOR_FIELDS

r = c.original
REFERENCE = "ab075fdc4283138506375104f42b169979073902"
FUSED, SPLIT = r.d.chain.FUSED, r.d.chain.SPLIT
VALIDATOR_FILES = {
    Path(module.__file__).resolve()
    for module in tuple(sys.modules.values())
    if getattr(module, "__file__", None)
    and Path(module.__file__).suffix == ".py"
    and Path(module.__file__).resolve().is_relative_to(c.ROOT)
}


def stamp(value):
    return datetime.fromisoformat(value).timestamp()


def median(values):
    return statistics.median(values) if values else None


def sign(value):
    return (value > 0) - (value < 0)


def original_record(rows, width, seed):
    relative = "results/vram-scaling/raw/records/" + r.d.key(rows, width, seed) + ".json"
    data = (c.ROOT / relative).read_bytes()
    if data != r.ev.blob(REFERENCE, relative):
        raise ValueError("Historical checkpoint differs from its published bytes")
    record = json.loads(data)
    result = record["result"]
    _, _, revision, manifest, _ = c.campaign_sources()
    with r.d.row_count(rows):
        anchor = r.read(r.d.chain.ANCHOR)
        r.checks.verify_record(result, seed, anchor, manifest, revision, workload=r.d.workload(width))
    return relative, data, result


def closing_receipt(path, record):
    files = sorted((r.RAW / "attempts").glob(path.stem + "-*.json"))
    entries = [(p, r.read(p)) for p in files]
    digest = r.ev.sha(path.read_bytes())
    closed = [
        (p, entry) for p, entry in entries
        if entry.get("status") == "closed"
        and entry.get("record_sha256") == digest
        and entry.get("producing_attempt") == record["attempt"]
    ]
    producers = [
        p for p, entry in entries
        if entry.get("attempt") == record["attempt"] and not entry.get("cache_only")
    ]
    if len(closed) != 1 or len(producers) != 1:
        raise ValueError("Missing unique closing receipt or producing attempt for " + path.stem)
    return digest, {p for p, _ in closed} | set(producers)


def period_rows(key, rows, width, seed, timing):
    output = []
    for block in timing["blocks"]:
        slots = [
            slot for slot in timing["telemetry"]["slots"]
            if slot["status"] == "sampled" and slot.get("block") == block["id"]
        ]
        points = [(s["query_start_s"] + s["query_end_s"]) / 2 for s in slots]
        bounds = [block["start_s"], *points, block["end_s"]]
        gaps = [right - left for left, right in zip(bounds, bounds[1:])]
        output.append(dict(
            key=key, rows=rows, width=width, seed=seed,
            round=block["round"], position=block["position"], backend=block["backend"],
            started_utc=block["started_utc"], finished_utc=block["finished_utc"],
            wall_seconds=block["wall_seconds"], cuda_seconds=block["cuda_ms"] / 1000,
            normalized_rows=block["normalized_rows"],
            rows_s=block["normalized_rows"] / block["wall_seconds"],
            in_period_samples=len(slots), maximum_query_gap_s=max(gaps),
        ))
    return output


def order_rows(key, rows, width, seed, old_timing, new_timing):
    output = []
    for turn, sequence in enumerate(old_timing["order"]):
        original = {
            b["backend"]: b["normalized_rows"] / b["wall_seconds"]
            for b in old_timing["blocks"] if b["round"] == turn
        }
        repeated = {
            b["backend"]: b["normalized_rows"] / b["wall_seconds"]
            for b in new_timing["blocks"] if b["round"] == turn
        }
        if set(original) != {FUSED, SPLIT} or set(repeated) != {FUSED, SPLIT}:
            raise ValueError("Incomplete matched backend pair")
        old_gain = 100 * (original[FUSED] / original[SPLIT] - 1)
        new_gain = 100 * (repeated[FUSED] / repeated[SPLIT] - 1)
        output.append(dict(
            key=key, rows=rows, width=width, seed=seed, round=turn, first=sequence[0],
            original_split_rows_s=original[SPLIT], original_fused_rows_s=original[FUSED],
            repeat_split_rows_s=repeated[SPLIT], repeat_fused_rows_s=repeated[FUSED],
            original_gain_pct=old_gain, repeat_gain_pct=new_gain,
            change_pp=new_gain - old_gain, sign_agrees=sign(new_gain) == sign(old_gain),
        ))
    return output


def wall_event_case(key, rows, width, seed, old_timing, new_timing):
    result = dict(key=key, rows=rows, width=width, seed=seed)
    for label, timing in (("original", old_timing), ("repeat", new_timing)):
        event_rates = {}
        for backend_label, backend in (("split", SPLIT), ("fused", FUSED)):
            blocks = [b for b in timing["blocks"] if b["backend"] == backend]
            if len(blocks) != 2:
                raise ValueError("Wall/event diagnostic requires both measured periods")
            event_rates[backend] = median([
                block["normalized_rows"] / (block["cuda_ms"] / 1000) for block in blocks
            ])
            prefix = label + "_" + backend_label
            result[prefix + "_cuda_rows_s"] = event_rates[backend]
            result[prefix + "_wall_minus_cuda_s"] = sum(
                block["wall_seconds"] - block["cuda_ms"] / 1000 for block in blocks
            )
            bursts = [burst for block in blocks for burst in block["bursts"]]
            result[prefix + "_bursts"] = len(bursts)
            result[prefix + "_maximum_burst_wall_minus_cuda_s"] = max(
                burst["end_s"] - burst["start_s"] - burst["cuda_ms"] / 1000
                for burst in bursts
            )
        rates = timing["median_rows_per_second"]
        result[label + "_wall_gain_pct"] = 100 * (rates[FUSED] / rates[SPLIT] - 1)
        result[label + "_cuda_gain_pct"] = 100 * (event_rates[FUSED] / event_rates[SPLIT] - 1)
    result["cuda_gain_change_pp"] = result["repeat_cuda_gain_pct"] - result["original_cuda_gain_pct"]
    result["wall_gain_change_pp"] = result["repeat_wall_gain_pct"] - result["original_wall_gain_pct"]
    return result


def audit():
    campaign_revision, controller, historical_revision, manifest, _ = c.campaign_sources()
    expected = list(c.jobs())
    expected_keys = [r.d.key(*job) for job in expected]
    units, matched, periods, orders, samples, wall_event = [], [], [], [], [], []
    inventory = {c.PIN, *VALIDATOR_FILES}
    baseline_files = {}
    sensor_slots = {"scheduled": 0, "sampled": 0, "missed": 0}
    for path in sorted((r.RAW / "records").glob("*.json")):
        if path.stem not in expected_keys:
            raise ValueError("Unregistered closed record " + path.stem)
        rows, width, seed = expected[expected_keys.index(path.stem)]
        record = r.read(path)
        c.validate(rows, width, seed, record, r.qualification_bytes(rows, width, seed))
        digest, receipts = closing_receipt(path, record)
        inventory.update({path, *receipts})
        units.append(dict(
            key=path.stem, rows=rows, width=width, seed=seed, status=record["status"],
            started_utc=record["started_utc"], finished_utc=record["finished_utc"],
            sha256=digest, path=str(path.relative_to(c.OUT)),
            device_processes_before=record.get("before", {}).get("compute_processes"),
            device_processes_after=record.get("after", {}).get("compute_processes"),
        ))
        if record["status"] != "measured":
            continue
        old_path, old_data, old = original_record(rows, width, seed)
        baseline_files[old_path] = r.ev.sha(old_data)
        new = record["result"]
        for field in ("source_fingerprints", "capture_audits"):
            if new["numerical"][field] != old["numerical"][field]:
                raise ValueError("Historical and repeated " + field + " differ")
        timing = new["timing"]
        if timing is None:
            telemetry = new["qualification_nvml"]
        else:
            old_rates = old["timing"]["median_rows_per_second"]
            new_rates = timing["median_rows_per_second"]
            old_gain = 100 * (old_rates[FUSED] / old_rates[SPLIT] - 1)
            new_gain = 100 * (new_rates[FUSED] / new_rates[SPLIT] - 1)
            matched.append(dict(
                key=path.stem, rows=rows, width=width, seed=seed,
                original_split_rows_s=old_rates[SPLIT], original_fused_rows_s=old_rates[FUSED],
                repeat_split_rows_s=new_rates[SPLIT], repeat_fused_rows_s=new_rates[FUSED],
                original_gain_pct=old_gain, repeat_gain_pct=new_gain, change_pp=new_gain - old_gain,
                split_change_pct=100 * (new_rates[SPLIT] / old_rates[SPLIT] - 1),
                fused_change_pct=100 * (new_rates[FUSED] / old_rates[FUSED] - 1),
                gain_sign_agrees=sign(new_gain) == sign(old_gain),
            ))
            periods.extend(period_rows(path.stem, rows, width, seed, timing))
            orders.extend(order_rows(path.stem, rows, width, seed, old["timing"], timing))
            wall_event.append(wall_event_case(path.stem, rows, width, seed, old["timing"], timing))
            telemetry = timing["telemetry"]
        for slot in telemetry["slots"]:
            if slot["status"] not in ("sampled", "missed"):
                raise ValueError("Unknown NVML slot status")
            sensor_slots["scheduled"] += 1
            sensor_slots[slot["status"]] += 1
            if slot["status"] != "sampled":
                continue
            samples.append(dict(
                key=path.stem, rows=rows, width=width, seed=seed,
                collection="qualification" if timing is None else "repeat",
                utc=slot["utc"], slot=slot["slot"], block=slot.get("block"),
                in_period=timing is not None and slot.get("block") is not None,
                query_start_s=slot["query_start_s"], query_end_s=slot["query_end_s"],
                **slot["values"],
            ))
    units.sort(key=lambda u: stamp(u["started_utc"]))
    if [u["key"] for u in units] != expected_keys[:len(units)]:
        raise ValueError("Closed checkpoints differ from the registered queue")
    for first, second in zip(units, units[1:]):
        if stamp(first["finished_utc"]) > stamp(second["started_utc"]):
            raise ValueError("Overlapping GPU checkpoints")
    matched.sort(key=lambda u: expected_keys.index(u["key"]))
    cells = {(u["seed"], u["rows"], u["width"]): u for u in matched}
    contrasts = []
    for seed in c.PLAN["timing_seeds"]:
        for width, high in ((4096, 3328), (12288, 2048)):
            low, upper = cells.get((seed, 512, width)), cells.get((seed, high, width))
            if low is None or upper is None:
                continue
            old = upper["original_gain_pct"] - low["original_gain_pct"]
            new = upper["repeat_gain_pct"] - low["repeat_gain_pct"]
            contrasts.append(dict(
                seed=seed, width=width, low_rows=512, high_rows=high,
                original_high_minus_low_pp=old, repeat_high_minus_low_pp=new,
                change_pp=new - old,
            ))
    in_period = [s for s in samples if s["in_period"]]
    def vals(field):
        return [s[field] for s in in_period if s.get(field) is not None]
    shape_summaries = []
    wall_event_shapes = []
    for rows, width in c.PLAN["qualification_shapes"]:
        group = [m for m in matched if (m["rows"], m["width"]) == (rows, width)]
        deltas = [m["change_pp"] for m in group]
        shape_summaries.append(dict(
            rows=rows, width=width, pairs=len(group),
            median_original_gain_pct=median([m["original_gain_pct"] for m in group]),
            median_repeat_gain_pct=median([m["repeat_gain_pct"] for m in group]),
            median_change_pp=median(deltas), min_change_pp=min(deltas, default=None),
            max_change_pp=max(deltas, default=None),
            positive_original=sum(m["original_gain_pct"] > 0 for m in group),
            positive_repeat=sum(m["repeat_gain_pct"] > 0 for m in group),
            signs_agree=sum(m["gain_sign_agrees"] for m in group),
        ))
        diagnostics = [v for v in wall_event if (v["rows"], v["width"]) == (rows, width)]
        diagnostic_summary = dict(rows=rows, width=width, cases=len(diagnostics))
        for field in (
            "original_wall_gain_pct", "repeat_wall_gain_pct",
            "original_cuda_gain_pct", "repeat_cuda_gain_pct",
            "cuda_gain_change_pp", "wall_gain_change_pp",
            "original_split_wall_minus_cuda_s", "original_fused_wall_minus_cuda_s",
            "repeat_split_wall_minus_cuda_s", "repeat_fused_wall_minus_cuda_s",
        ):
            values = [v[field] for v in diagnostics]
            diagnostic_summary[field] = dict(
                median=median(values), minimum=min(values, default=None), maximum=max(values, default=None)
            )
        wall_event_shapes.append(diagnostic_summary)
    measured_keys = {m["key"] for m in matched}
    summary = dict(
        campaign_revision=campaign_revision, controller_sha256=controller,
        historical_revision=historical_revision, historical_source_sha256=manifest,
        validator_sha256={str(p.relative_to(c.ROOT)): r.ev.sha(p.read_bytes()) for p in sorted(VALIDATOR_FILES)},
        registered_start_utc=c.PLAN["start_utc"], registered_end_utc=c.PLAN["end_utc"],
        registered_timing_cases=30, closed_units=len(units), matched_cases=len(matched),
        qualification_units=sum(u["seed"] == c.PLAN["qualification_seed"] and u["status"] == "measured" for u in units),
        complete_seeds=[seed for seed in c.PLAN["timing_seeds"] if sum(m["seed"] == seed for m in matched) == 6],
        failed_units=[u["key"] for u in units if u["status"] != "measured"],
        missing_timing=[r.d.key(*job) for job in expected if job[2] != c.PLAN["qualification_seed"] and r.d.key(*job) not in measured_keys],
        shapes=shape_summaries,
        posthoc_wall_event=dict(cases=len(wall_event), shapes=wall_event_shapes),
        sensor_slots=sensor_slots,
        resources=dict(
            checkpoint_wall_minutes=sum(stamp(u["finished_utc"]) - stamp(u["started_utc"]) for u in units) / 60,
            cuda_minutes=sum(p["cuda_seconds"] for p in periods) / 60,
            period_wall_minutes=sum(p["wall_seconds"] for p in periods) / 60,
            periods=len(periods), in_period_samples=len(in_period),
            median_gpu_busy_pct=median(vals("gpu_busy_pct")), median_power_w=median(vals("power_w")),
            peak_power_w=max(vals("power_w"), default=None),
            peak_period_vram_mib=max(vals("vram_used_mib"), default=None),
            peak_temperature_c=max(vals("temperature_c"), default=None),
            largest_period_query_gap_s=max((p["maximum_query_gap_s"] for p in periods), default=None),
            observed_field_counts={field: len(vals(field)) for field in SENSOR_FIELDS},
        ),
        order_sign_agreement=sum(o["sign_agrees"] for o in orders), matched_orders=len(orders),
        historical_file_sha256=baseline_files,
    )
    return units, matched, periods, orders, samples, contrasts, wall_event, summary, inventory


def csv_bytes(rows, fields):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def fmt(value, digits=3, signed=False):
    if value is None:
        return "—"
    return format(value, ("+" if signed else "") + "." + str(digits) + "f")


def report_text(summary):
    lines = [
        "# Same-input H100 repeat across two dates", "",
        f"The November 30 campaign is {summary['state']}. "
        f"{summary['matched_cases']}/30 registered timing cases and "
        f"{summary['qualification_units']}/6 fresh numerical qualifications have closed receipts. "
        f"{len(summary['complete_seeds'])}/5 seeds have all six repeated shapes.", "",
        "Each pair compares the same seed, immutable inputs, weights, residual kernel binaries, "
        "backend order and four 24-second periods with its November 29 measurement. "
        "Every accepted timing case passed the four-output checks before and after timing. "
        "These are paired observations across dates on one H100.", "",
        "| Rows | Output width | Pairs | Original median gain | Repeat median gain | Median paired change, pp | Paired change range, pp | Same gain sign |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for shape in summary["shapes"]:
        lines.append(
            f"| {shape['rows']:,} | {shape['width']:,} | {shape['pairs']}/5 | "
            f"{fmt(shape['median_original_gain_pct'], signed=True)}% | "
            f"{fmt(shape['median_repeat_gain_pct'], signed=True)}% | "
            f"{fmt(shape['median_change_pp'], signed=True)} | "
            f"{fmt(shape['min_change_pp'], signed=True)} to {fmt(shape['max_change_pp'], signed=True)} | "
            f"{shape['signs_agree']}/{shape['pairs']} |"
        )
    lines.extend([
        "",
        "Original and repeated medians in the table use the same completed pairs. "
        "The change column is the median of individual paired gain changes. "
        "The repeated seeds retain their original identities.", "",
        "[Every paired throughput and gain](matched.csv) · [Both backend orders](orders.csv) · "
        "[Within-width high-minus-low comparisons](contrasts.csv)", "",
    ])
    if summary["missing_timing"]:
        lines.extend([
            f"{len(summary['missing_timing'])} timing cells remain uncompleted. "
            "The machine-readable summary lists their keys. Completed four-period cases alone enter the comparison.", "",
        ])
    if summary["failed_units"]:
        lines.extend(["Failed closed units are " + ", ".join(summary["failed_units"]) + ".", ""])
    lines.extend([
        "## Exploratory wall and CUDA-event timing", "",
        "This post-hoc CPU analysis compares two recorded clocks for every accepted case. "
        "For each backend, the event rate is the median of the two measured-period values "
        "normalized rows divided by coordinated CUDA-event seconds. "
        "Event gain is 100 × (fused event rate / split event rate − 1). "
        "The registered results above use the recorded period wall rates.", "",
        "| Rows | Output width | Pairs | Original wall gain | Repeat wall gain | Original event gain | Repeat event gain |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for shape in summary["posthoc_wall_event"]["shapes"]:
        lines.append(
            f"| {shape['rows']:,} | {shape['width']:,} | {shape['cases']} | "
            f"{fmt(shape['original_wall_gain_pct']['median'], signed=True)}% | "
            f"{fmt(shape['repeat_wall_gain_pct']['median'], signed=True)}% | "
            f"{fmt(shape['original_cuda_gain_pct']['median'], signed=True)}% | "
            f"{fmt(shape['repeat_cuda_gain_pct']['median'], signed=True)}% |"
        )
    lines.extend([
        "",
        "The diagnostic CSV also sums wall seconds minus event seconds across the two measured "
        "periods per backend and records the largest individual burst difference. Warm-up periods "
        "are excluded. A coordinated event interval spans all eight streams once. "
        "The shape summary preserves each diagnostic's median and range. "
        "Attribution of elapsed differences requires additional instrumentation. "
        "[Per-case wall/event diagnostics](wall-event.csv)", "",
    ])
    res = summary["resources"]
    lines.extend([
        f"The new checkpoint intervals cover {res['checkpoint_wall_minutes']:.2f} minutes. "
        f"{res['periods']} completed throughput periods contain {res['cuda_minutes']:.2f} CUDA-event minutes "
        f"and {res['period_wall_minutes']:.2f} period wall minutes.", "",
        f"{res['in_period_samples']:,} in-period NVML observations have median GPU activity "
        f"{fmt(res['median_gpu_busy_pct'], 1)}%, median power {fmt(res['median_power_w'], 1)} W, "
        f"peak power {fmt(res['peak_power_w'], 1)} W, peak resident memory "
        f"{fmt(res['peak_period_vram_mib'] / 1024 if res['peak_period_vram_mib'] is not None else None, 2)} GiB "
        f"and peak temperature {fmt(res['peak_temperature_c'], 0)} °C. "
        f"The largest boundary-inclusive query gap in any completed period is "
        f"{fmt(res['largest_period_query_gap_s'], 3)} seconds. "
        "These summaries describe the observed samples. Each period retains its sample count and query-gap audit.", "",
        f"Across qualification and timing observations, {summary['sensor_slots']['sampled']:,} of "
        f"{summary['sensor_slots']['scheduled']:,} scheduled NVML slots were sampled and "
        f"{summary['sensor_slots']['missed']:,} were missed. "
        "The summary records the observed count for every in-period metric. "
        "Original slots, including query errors and missing field values, remain in the raw records.", "",
        f"The fused-gain sign agrees across dates in {summary['order_sign_agreement']}/{summary['matched_orders']} "
        "matched backend orders. The per-order table preserves both absolute rates.", "",
        "The high-minus-low comparisons jointly change matrix size, graph work and memory residency. "
        "They describe the six registered synthetic shapes and the recorded H100 software stack. "
        "This study supplies matched repeats of five existing seeds.", "",
        "[Registered protocol](../../experiments/cross-day-repeat/PLAN.md) · "
        "[Issue #72](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/72) · "
        "[Source pin](source-pin.json) · [Summary](summary.json) · "
        "[Closed units and hashes](units.csv) · [Periods and coverage](periods.csv) · "
        "[Device samples](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)", "",
        "Rebuild the current report by running python3 experiments/cross-day-repeat/report.py. "
        "At collection closure add --closed. "
        "Check an exported snapshot with python3 experiments/cross-day-repeat/report.py --verify. "
        "Verification checks the frozen sources, historical bytes, numerical evidence, matched fingerprints, "
        "closing receipts, timing order and exported tables on CPU.", "",
    ])
    return "\n".join(lines).encode()


TABLE_FIELDS = {
    "units.csv": ["key", "rows", "width", "seed", "status", "started_utc", "finished_utc", "sha256", "path", "device_processes_before", "device_processes_after"],
    "matched.csv": ["key", "rows", "width", "seed", "original_split_rows_s", "original_fused_rows_s", "repeat_split_rows_s", "repeat_fused_rows_s", "original_gain_pct", "repeat_gain_pct", "change_pp", "split_change_pct", "fused_change_pct", "gain_sign_agrees"],
    "periods.csv": ["key", "rows", "width", "seed", "round", "position", "backend", "started_utc", "finished_utc", "wall_seconds", "cuda_seconds", "normalized_rows", "rows_s", "in_period_samples", "maximum_query_gap_s"],
    "orders.csv": ["key", "rows", "width", "seed", "round", "first", "original_split_rows_s", "original_fused_rows_s", "repeat_split_rows_s", "repeat_fused_rows_s", "original_gain_pct", "repeat_gain_pct", "change_pp", "sign_agrees"],
    "device-samples.csv": ["key", "rows", "width", "seed", "collection", "utc", "slot", "block", "in_period", "query_start_s", "query_end_s", "gpu_busy_pct", "memory_busy_pct", "vram_used_mib", "vram_total_mib", "power_w", "power_limit_w", "temperature_c", "sm_clock_mhz", "memory_clock_mhz"],
    "contrasts.csv": ["seed", "width", "low_rows", "high_rows", "original_high_minus_low_pp", "repeat_high_minus_low_pp", "change_pp"],
    "wall-event.csv": ["key", "rows", "width", "seed",
        "original_split_cuda_rows_s", "original_split_wall_minus_cuda_s", "original_split_bursts", "original_split_maximum_burst_wall_minus_cuda_s",
        "original_fused_cuda_rows_s", "original_fused_wall_minus_cuda_s", "original_fused_bursts", "original_fused_maximum_burst_wall_minus_cuda_s",
        "original_wall_gain_pct", "original_cuda_gain_pct",
        "repeat_split_cuda_rows_s", "repeat_split_wall_minus_cuda_s", "repeat_split_bursts", "repeat_split_maximum_burst_wall_minus_cuda_s",
        "repeat_fused_cuda_rows_s", "repeat_fused_wall_minus_cuda_s", "repeat_fused_bursts", "repeat_fused_maximum_burst_wall_minus_cuda_s",
        "repeat_wall_gain_pct", "repeat_cuda_gain_pct", "cuda_gain_change_pp", "wall_gain_change_pp"],
}


def build(closed=False, verify=False):
    units, matched, periods, orders, samples, contrasts, wall_event, summary, inventory = audit()
    if verify:
        previous = r.read(c.OUT / "summary.json")
        closed = previous["state"] in ("closed", "complete")
    summary["state"] = "complete" if len(matched) == 30 else "closed" if closed else "collecting"
    tables = (units, matched, periods, orders, samples, contrasts, wall_event)
    outputs = {name: csv_bytes(rows, TABLE_FIELDS[name]) for name, rows in zip(TABLE_FIELDS, tables)}
    outputs["summary.json"] = (json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    outputs["REPORT.md"] = report_text(summary)
    inventory.update(c.ROOT / name for name in summary["historical_file_sha256"])
    inventory.update(c.ROOT / name for name in c.CONTROL_NAMES)
    inventory.update(p for p in r.RAW.rglob("*") if p.is_file())
    inventory.add(Path(__file__).resolve())
    payloads = {str(p.relative_to(c.ROOT)): p.read_bytes() for p in inventory}
    payloads.update({str((c.OUT / n).relative_to(c.ROOT)): data for n, data in outputs.items()})
    outputs["SHA256SUMS"] = "".join(
        r.ev.sha(data) + "  " + name + "\n" for name, data in sorted(payloads.items())
    ).encode()
    if verify:
        for name, data in outputs.items():
            if (c.OUT / name).read_bytes() != data:
                raise ValueError("Export differs from reconstructed evidence for " + name)
    else:
        c.OUT.mkdir(parents=True, exist_ok=True)
        for name, data in outputs.items():
            r.io_utils.atomic(c.OUT / name, data)
    print(
        summary["state"], len(units), "closed units", len(matched), "matched timing cases",
        len(periods), "complete periods", summary["resources"]["in_period_samples"], "in-period samples",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    build(closed=args.closed, verify=args.verify)
