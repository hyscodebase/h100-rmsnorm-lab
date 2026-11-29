"""Recheck the extension on CPU and export its throughput, device samples and receipts."""

import csv
from datetime import datetime, timezone
import io
import statistics
from collections import defaultdict
import argparse

import runner as r
import design as d
import tail
import study


def stamp(text):
    return datetime.fromisoformat(text).timestamp()


def median(vals):
    return statistics.median(vals) if vals else None


def csv_file(name, columns, records):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    r.io_utils.atomic(d.ARTIFACT / name, buf.getvalue().encode())


def receipt(path, directory, producer, old=False):
    entries = [r.read(p) for p in directory.glob(path.stem + "-*.json")]
    sha = r.ev.sha(path.read_bytes())
    if old:
        valid = [
            a
            for a in entries
            if a.get("outcome") in ("saved", "recovered")
            and a.get("raw_sha256") == sha
            and a.get("producing_attempt_id") == producer
        ]
        tokens = {a["attempt_id"] for a in entries if not a["cache_only"]}
    else:
        valid = [
            a
            for a in entries
            if a.get("status") == "closed"
            and a.get("record_sha256") == sha
            and a.get("producing_attempt") == producer
        ]
        tokens = {a["attempt"] for a in entries if not a["cache_only"]}
    if len(valid) != 1 or producer not in tokens:
        raise ValueError("Missing unique closing receipt or producer: " + path.stem)
    return sha


def accepted():
    old_root = d.ARTIFACT / "continuation/raw"
    revision = r.ev.checked_pin()
    original_start, original_end = study.BEGIN, study.END
    try:
        study.BEGIN, study.END = d.START, d.END
        for path in sorted((old_root / "records").glob("*.json")):
            record = r.read(path)
            raw = record["result"]
            job = study.Job("paired", int(path.stem.split("-")[1][1:]), tail.SEED)
            if job.width not in tail.TAIL or path.stem != job.key or raw["seed"] != tail.SEED:
                raise ValueError("Unexpected continuation checkpoint")
            qual = r.read(r.ev.RECORDS / (job.qualification.key + ".json"))["result"]
            r.ev.verify_job(job, record, revision, qual)
            anchor = r.read(r.ev.RECORDS / "paired-w8192-s4210.json")["result"]
            if r.ev.common_fingerprints(raw) != r.ev.common_fingerprints(anchor):
                raise ValueError("Continuation input mismatch")
            sha = receipt(path, old_root / "attempts", record["producing_attempt_id"], True)
            yield path, "continuation", 512, job.width, raw["seed"], record, sha
    finally:
        study.BEGIN, study.END = original_start, original_end
    inputs = {}
    for path in sorted((r.RAW / "records").glob("*.json")):
        rows, width, seed = [int(k[1:]) for k in path.stem.split("-")]
        record = r.read(path)
        r.validate(rows, width, seed, record, r.qualification_bytes(rows, width, seed))
        sha = receipt(path, r.RAW / "attempts", record["attempt"])
        if record["status"] == "measured":
            common = r.ev.common_fingerprints(record["result"])
            if inputs.setdefault((rows, seed), common) != common:
                raise ValueError("Width pairs differ at a common row count and seed")
        yield path, "qualification" if seed == d.QUAL else "scaling", rows, width, seed, record, sha


def resource_summary(units, periods, samples, start, stop):
    lower = datetime.fromtimestamp(start, timezone.utc)
    upper = datetime.fromtimestamp(stop, timezone.utc)
    intervals = [
        (
            max(datetime.fromisoformat(u["started_utc"]), lower),
            min(datetime.fromisoformat(u["finished_utc"]), upper),
        )
        for u in units
    ]
    active = sum((end - begin).total_seconds() for begin, end in intervals if end > begin)
    b = [x for x in periods if start <= stamp(x["finished_utc"]) < stop]
    s = [x for x in samples if x["in_period"] and start <= stamp(x["utc"]) < stop]

    def vals(k):
        return [v[k] for v in s if v.get(k) is not None]

    return {
        "benchmark_wall_min": active / 60,
        "cuda_min": sum(x["cuda_seconds"] for x in b) / 60,
        "throughput_windows": len(b),
        "in_period_samples": len(s),
        "median_gpu_busy_pct": median(vals("gpu_busy_pct")),
        "median_power_w": median(vals("power_w")),
        "peak_power_w": max(vals("power_w"), default=None),
        "peak_vram_mib": max(vals("vram_used_mib"), default=None),
        "peak_c": max(vals("temperature_c"), default=None),
    }


def full_report():
    units, periods, samples = [], [], []
    for path, kind, rows, width, seed, record, sha in accepted():
        key = record["key"]
        unit = {
            "key": key,
            "kind": kind,
            "rows": rows,
            "width": width,
            "seed": seed,
            "status": record["status"],
            "started_utc": record["started_utc"],
            "finished_utc": record["finished_utc"],
            "sha256": sha,
            "path": str(path.relative_to(d.ARTIFACT)),
            "fused_rows_s": None,
            "split_rows_s": None,
            "gain_pct": None,
            "input_output_gib": None,
            "correctness_reference_gib": None,
            "torch_peak_alloc_gib": None,
            "torch_peak_reserve_gib": None,
            "median_period_vram_pct": None,
            "peak_period_vram_gib": None,
            "qualification_peak_gib": None,
            "qualification_peak_pct": None,
            "device_processes_before": record.get("before", {}).get("compute_processes"),
            "device_processes_after": record.get("after", {}).get("compute_processes"),
        }
        units.append(unit)
        if record["status"] != "measured":
            continue
        raw = record["result"]
        unit.update(
            input_output_gib=raw["numerical"]["buffers"]["input_and_output_bytes"] / 2**30,
            correctness_reference_gib=8 * 32 * rows * 2 * (3 * 4096 + width) / 2**30,
            torch_peak_alloc_gib=raw["pytorch_peak_allocated_bytes"] / 2**30,
            torch_peak_reserve_gib=raw["pytorch_peak_reserved_bytes"] / 2**30,
        )
        timing = raw["timing"]
        if timing:
            rates = timing["median_rows_per_second"]
            unit.update(
                fused_rows_s=rates[d.chain.FUSED],
                split_rows_s=rates[d.chain.SPLIT],
                gain_pct=r.ev.effect(raw),
            )
            for block in timing["blocks"]:
                periods.append(
                    {
                        "key": key,
                        "kind": kind,
                        "rows": rows,
                        "width": width,
                        "seed": seed,
                        "backend": block["backend"],
                        "round": block["round"],
                        "position": block["position"],
                        "started_utc": block["started_utc"],
                        "finished_utc": block["finished_utc"],
                        "cuda_seconds": block["cuda_ms"] / 1000,
                        "wall_seconds": block["wall_seconds"],
                        "completed_graphs": block["completed_graphs"],
                        "normalized_rows": block["normalized_rows"],
                        "rows_s": block["normalized_rows"] / block["wall_seconds"],
                    }
                )
            slots = timing["telemetry"]["slots"]
        else:
            slots = raw["qualification_nvml"]["slots"]
            peak, total = r.memory(record)
            unit.update(qualification_peak_gib=peak / 1024, qualification_peak_pct=100 * peak / total)
        occupancy, used = [], []
        for s in slots:
            if s["status"] != "sampled":
                continue
            vals = s["values"]
            in_period = bool(timing) and s.get("block") is not None
            samples.append(
                {
                    "key": key,
                    "kind": kind,
                    "utc": s["utc"],
                    "slot": s["slot"],
                    "block": s.get("block"),
                    "in_period": in_period,
                    **vals,
                }
            )
            if in_period and vals["vram_used_mib"] is not None and vals["vram_total_mib"]:
                used.append(vals["vram_used_mib"] / 1024)
                occupancy.append(100 * vals["vram_used_mib"] / vals["vram_total_mib"])
        unit["median_period_vram_pct"] = median(occupancy)
        unit["peak_period_vram_gib"] = max(used, default=None)
    units.sort(key=lambda u: u["started_utc"])
    for x, y in zip(units, units[1:]):
        if stamp(x["finished_utc"]) > stamp(y["started_utc"]):
            raise ValueError("Overlapping GPU checkpoints")
    high_path = d.ARTIFACT / "high-shapes.json"
    high = {int(k): v for k, v in r.read(high_path).items()} if high_path.exists() else {}
    by_seed = defaultdict(dict)
    for u in units:
        if u["kind"] == "scaling" and u["gain_pct"] is not None:
            by_seed[u["seed"]][(u["rows"], u["width"])] = u
    next_primary = None
    if high:
        expected = [
            (seed, rows, width) for i, seed in enumerate(d.SEEDS) for rows, width in r.shape_order(high, i)
        ]
        observed = [
            (u["seed"], u["rows"], u["width"])
            for u in units
            if u["kind"] == "scaling" and u["status"] == "measured"
        ]
        if observed != expected[: len(observed)]:
            raise ValueError("The observed timing sequence differs from the registered rotation")
        if len(observed) < len(expected):
            seed, rows, width = expected[len(observed)]
            next_primary = {"seed": seed, "rows": rows, "width": width, "key": d.key(rows, width, seed)}
    contrasts = []
    complete = []
    for seed, cells in sorted(by_seed.items()):
        grid = set(r.shape_order(high, 0))
        if cells.keys() == grid:
            complete.append(seed)
        for w in d.WIDTHS:
            if (d.BASE, w) in cells and (high[w], w) in cells:
                low, hi = cells[d.BASE, w], cells[high[w], w]
                contrasts.append(
                    {
                        "seed": seed,
                        "width": w,
                        "all_six": cells.keys() == grid,
                        "high_rows": high[w],
                        "low_gain_pct": low["gain_pct"],
                        "high_gain_pct": hi["gain_pct"],
                        "high_minus_low_pp": hi["gain_pct"] - low["gain_pct"],
                        "fused_rows_s_change_pct": 100 * (hi["fused_rows_s"] / low["fused_rows_s"] - 1),
                        "split_rows_s_change_pct": 100 * (hi["split_rows_s"] / low["split_rows_s"] - 1),
                    }
                )
    old = r.read(r.ev.OUT / "summary.json")
    old_contrasts = {int(k): v for k, v in old["complete_seed_contrasts_pp"].items()}
    ten = {
        v["width"]: v["gain_percent"]
        for v in old["rows"]
        if v["kind"] == "paired" and v["seed"] == tail.SEED
    }
    for u in units:
        if u["kind"] == "continuation":
            if u["width"] in ten:
                raise ValueError("The extension double-counts an older width")
            ten[u["width"]] = u["gain_pct"]
    completed_ten = set(ten) == set(study.WIDTHS)
    if completed_ten:
        old_contrasts[tail.SEED] = ten[4096] - ten[12288]
    terminal_file = d.ARTIFACT / "terminal.json"
    stop = d.END + 0.001
    summary = {
        "registered_start_utc": datetime.fromtimestamp(d.START, timezone.utc).isoformat(),
        "registered_end_utc": datetime.fromtimestamp(d.END, timezone.utc).isoformat(),
        "high_shapes": high,
        "next_registered_primary": next_primary,
        "complete_scaling_seeds": complete,
        "width_contrasts": contrasts,
        "seed_4210_complete": completed_ten,
        "seed_4210_gains": ten,
        "terminal": r.read(terminal_file) if terminal_file.exists() else None,
        "old_primary_pp": old["median_contrast_pp"],
        "updated_primary_pp": median(list(old_contrasts.values())),
        "updated_n": len(old_contrasts),
        "updated_positive": sum(i > 0 for i in old_contrasts.values()),
        "resources": resource_summary(units, periods, samples, d.START, stop),
        "qualification_peak_gib": max(
            (u["qualification_peak_gib"] for u in units if u["qualification_peak_gib"] is not None),
            default=None,
        ),
        "all_exported_sensor_samples": len(samples),
        "hours": [
            resource_summary(units, periods, samples, d.START, d.START + 3600),
            resource_summary(units, periods, samples, d.START + 3600, stop),
        ],
    }
    return units, periods, samples, summary


def fmt(x, decimals=2):
    return "—" if x is None else f"{x:,.{decimals}f}"


def round_rates(periods):
    by_case = defaultdict(list)
    for period in periods:
        by_case[period["key"], period["round"]].append(period)
    rows = []
    for (key, turn), pair in sorted(by_case.items()):
        if len(pair) != 2 or sorted(p["position"] for p in pair) != [0, 1]:
            raise ValueError("Incomplete counterbalanced pair in a closed timing case")
        rates = {p["backend"]: p["rows_s"] for p in pair}
        lead = min(pair, key=lambda p: p["position"])
        rows.append(
            {
                "key": key,
                "kind": lead["kind"],
                "rows": lead["rows"],
                "width": lead["width"],
                "seed": lead["seed"],
                "round": turn,
                "first": lead["backend"],
                "fused_rows_s": rates[d.chain.FUSED],
                "split_rows_s": rates[d.chain.SPLIT],
                "round_gain_pct": 100 * (rates[d.chain.FUSED] / rates[d.chain.SPLIT] - 1),
            }
        )
    return rows


def write_outputs(closed=False):
    if closed:
        if datetime.now(timezone.utc).timestamp() < d.END:
            raise ValueError("The registered two-hour window is still open")
        for guard in (r.STATE, r.STATE / "supervisor"):
            if (guard / ".worker.lock").exists() and r.io_utils.lab.worker_active(guard):
                raise ValueError("A collection worker is still active")
    units, windows, sensors, summary = full_report()
    if not units:
        return
    csv_file("units.csv", list(units[0]), units)
    if windows:
        csv_file("periods.csv", list(windows[0]), windows)
        orders = round_rates(windows)
        csv_file("orders.csv", list(orders[0]), orders)
        by_case = defaultdict(list)
        for row in orders:
            if row["kind"] == "scaling":
                by_case[row["key"]].append(row["round_gain_pct"])
        summary["scaled_order_check"] = {
            "cases": len(by_case),
            "both_positive": sum(min(v) > 0 for v in by_case.values()),
            "both_negative": sum(max(v) < 0 for v in by_case.values()),
            "includes_zero_or_opposite_signs": sum(min(v) <= 0 <= max(v) for v in by_case.values()),
        }
    if sensors:
        csv_file("device-samples.csv", list(sensors[0]), sensors)
    contrasts = summary["width_contrasts"]
    if contrasts:
        csv_file("contrasts.csv", list(contrasts[0]), contrasts)
    hours = [
        {
            "hour": i,
            "start_utc": datetime.fromtimestamp(d.START + 3600 * (i - 1), timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(d.START + 3600 * i, timezone.utc).isoformat(),
            **h,
        }
        for i, h in enumerate(summary["hours"], 1)
    ]
    csv_file("hours.csv", list(hours[0]), hours)
    summary["state"] = "closed" if closed else "collecting"
    r.io_utils.put(d.ARTIFACT / "summary.json", summary)
    usable = [u for u in units if u["kind"] == "scaling" and u["status"] == "measured"]
    res = summary["resources"]
    lines = [
        "# Batch size, VRAM residency and fused RMSNorm on one H100",
        "",
        f"The November 29 follow-up is {summary['state']}. {len(units)} checkpoints have closed receipts. "
        f"There are {len(usable)} valid scaled timing cases and {len(summary['complete_scaling_seeds'])} complete six-condition seeds.",
        "",
        "## Continuation of the earlier comparison",
        "",
        f"The original nine-seed median difference between widths 4096 and 12288 was {summary['old_primary_pp']:+.3f} pp. "
        f"Across the {summary['updated_n']} complete seeds now available it is {summary['updated_primary_pp']:+.3f} pp "
        f"with {summary['updated_positive']} positive contrasts. Seed 4210 spans the two collection windows.",
        "",
        "## Scaled projection throughput",
        "",
        "Rates and relative gains below are medians across the available independent timing seeds for each shape. VRAM percentage is the median of the per-case in-period NVML medians. Active tensor bytes cover both inputs, intermediates, outputs and weights. The retained four-output correctness references are separate device allocations.",
        "",
        "| Rows | Output width | Seeds | Split, M rows/s | Fused, M rows/s | Gain | Positive / ≥1% | Active tensors GiB | Reference GiB | NVML residency |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for shape in sorted({(u["width"], u["rows"]) for u in usable}):
        vals = [u for u in usable if (u["width"], u["rows"]) == shape]
        gains = [u["gain_pct"] for u in vals]
        lines.append(
            f"| {shape[1]:,} | {shape[0]:,} | {len(vals)} | {median([u['split_rows_s'] for u in vals]) / 1e6:.3f} | "
            f"{median([u['fused_rows_s'] for u in vals]) / 1e6:.3f} | {median(gains):+.3f}% | "
            f"{sum(v > 0 for v in gains)} / {sum(v >= 1 for v in gains)} | {vals[0]['input_output_gib']:.2f} | "
            f"{vals[0]['correctness_reference_gib']:.2f} | {fmt(median([u['median_period_vram_pct'] for u in vals if u['median_period_vram_pct'] is not None]))}% |"
        )
    if summary["high_shapes"]:
        lines.extend(
            [
                "",
                "### Device memory calibration",
                "",
                "| Output width | Rows | Observed peak GiB | Device capacity used |",
                "|---:|---:|---:|---:|",
            ]
        )
        for u in sorted(
            (u for u in units if u["kind"] == "qualification" and u["status"] == "measured"),
            key=lambda x: (x["width"], x["rows"]),
        ):
            lines.append(
                f"| {u['width']:,} | {u['rows']:,} | {u['qualification_peak_gib']:.2f} | "
                f"{u['qualification_peak_pct']:.2f}% |"
            )
        lines.extend(["", "The primary high shapes were selected by the registered 128-row grid rule."])
        for w, h in summary["high_shapes"].items():
            u = next(u for u in units if (u["kind"], u["width"], u["rows"]) == ("qualification", w, h))
            pct = u["qualification_peak_pct"]
            if not 100 * d.BAND[0] <= pct <= 100 * d.BAND[1]:
                lines.append(
                    f"The selected {h:,}-row qualification at width {w:,} reached {pct:.2f}% "
                    f"of reported capacity, outside the calibration band of {100 * d.BAND[0]:.0f}–{100 * d.BAND[1]:.0f}%."
                )
    if contrasts:
        lines.extend(
            [
                "",
                "### Matched change at high versus baseline rows",
                "",
                "| Width | Low/high pairs | Median fusion gain change (pp) | Range (pp) | Fused rows/s change | Split rows/s change |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for width in d.WIDTHS:
            pairs = [v for v in contrasts if v["width"] == width]
            c = [v["high_minus_low_pp"] for v in pairs]
            if c:
                lines.append(
                    f"| {width:,} | {len(c)} | {median(c):+.3f} | {min(c):+.3f} to {max(c):+.3f} | "
                    f"{median([v['fused_rows_s_change_pct'] for v in pairs]):+.2f}% | "
                    f"{median([v['split_rows_s_change_pct'] for v in pairs]):+.2f}% |"
                )
        lines.extend(
            [
                "",
                "The final two columns give descriptive, within-seed changes in absolute rows/s. "
                "Increasing rows changes the matrix dimensions, graph work and memory residency together.",
            ]
        )
    lines.extend(
        [
            "",
            "## Resource observations",
            "",
            f"The union of remote checkpoint intervals covers {res['benchmark_wall_min']:.2f} minutes. "
            f"The {res['throughput_windows']} coordinated CUDA periods total {res['cuda_min']:.2f} minutes. "
            f"Their {res['in_period_samples']:,} observed sensor samples give median GPU activity {fmt(res['median_gpu_busy_pct'], 1)}%, "
            f"median power {fmt(res['median_power_w'], 1)} W and peak VRAM {fmt(res['peak_vram_mib'] / 1024 if res['peak_vram_mib'] else None)} GiB. "
            f"Peak sampled power was {fmt(res['peak_power_w'], 1)} W and peak temperature was {fmt(res['peak_c'], 0)} °C.",
            "",
            "Setup, validation and host transfers are included in process wall time. Qualification-only samples have their own markers in the export. "
            "The hourly table splits process intervals at the boundary, assigns a whole CUDA period to its finish hour, and bins each sensor sample by its timestamp. "
            "The 24-second scaling protocol and the matched 48-second continuation are recorded separately in the unit table.",
            "",
            "[Protocol](../../experiments/vram-scaling/PLAN.md) · [Source pin](source-pin.json) · [Units and hashes](units.csv) · "
            "[Backend periods](periods.csv) · [Device samples](device-samples.csv) · [Hourly device use](hours.csv) · [Machine-readable summary](summary.json)",
            "",
        ]
    )
    if summary.get("scaled_order_check", {}).get("cases"):
        check = summary["scaled_order_check"]
        lines.extend(
            [
                f"In the descriptive order check, {check['both_positive']}/{check['cases']} scaled cases "
                f"favored fusion in both orders and {check['both_negative']} favored split in both. "
                f"{check['includes_zero_or_opposite_signs']} cases changed sign or included a zero. "
                "Each case still contributes one preregistered gain. [Per-order throughput](orders.csv)",
                "",
            ]
        )
    monitored = [
        u
        for u in units
        if u["device_processes_before"] is not None and u["device_processes_after"] is not None
    ]
    idle = sum(u["device_processes_before"] == 0 and u["device_processes_after"] == 0 for u in monitored)
    if monitored:
        lines.extend(
            [
                f"The before/after NVML snapshots found zero active compute processes at both boundaries of "
                f"{idle}/{len(monitored)} checkpoints with process-count observations.",
                "",
            ]
        )
    terminal = summary["terminal"]
    if terminal:
        lines.extend(
            [
                f"The primary queue closed with {terminal['available_s']:.1f} seconds available. "
                f"The optional final qualification needed an estimated {terminal['probe_required_s']:.1f} seconds. "
                f"Its ledger records {terminal['submissions']} submission(s). [Closing decision](terminal.json)",
                "",
            ]
        )
        extra = next(
            (
                u
                for u in units
                if u["key"] == terminal.get("key") and u["qualification_peak_gib"] is not None
            ),
            None,
        )
        if extra:
            lines.extend(
                [
                    f"The separate {extra['rows']:,}-row closing qualification at width {extra['width']:,} "
                    f"passed the four-output reference check and peaked at {extra['qualification_peak_gib']:.2f} GiB "
                    f"({extra['qualification_peak_pct']:.2f}%). This unit contributes one memory observation and zero throughput periods.",
                    "",
                ]
            )
    if closed:
        closure_file = d.ARTIFACT / "closure.json"
        if closure_file.is_file():
            observed = r.read(closure_file)
            lines.extend(
                [
                    f"At {observed['observed_utc']} the shared per-user GPU lock was {observed['remote_lock']}. "
                    f"The post-window device query reported {observed['values']['gpu_busy_pct']:.0f}% GPU activity and "
                    f"{observed['values']['used_mib']:,.0f} MiB in use. [Closing device observation](closure.json)",
                    "",
                ]
            )
        lines.extend(
            [
                "[Download and verify the frozen evidence ZIP](session-data.zip) · "
                "[Cumulative Korean portfolio PDF](../../output/pdf/H100_RMSNorm_연구누적기록.pdf)",
                "",
            ]
        )
        if summary["next_registered_primary"]:
            nxt = summary["next_registered_primary"]
            lines.extend(
                [
                    f"The next unmeasured primary cell in the recorded rotation is seed {nxt['seed']}, "
                    f"{nxt['rows']:,} rows and output width {nxt['width']:,}.",
                    "",
                ]
            )
    lines.extend(
        [
            "## Reproduce or resume",
            "",
            "On a checkout with the historical commits, rebuild the tables with "
            "`python3 experiments/vram-scaling/report.py` during collection and add `--closed` after the cutoff. "
            "The closing ZIP can be checked offline by extracting it and running `python3 -I verify.py`.",
            "",
            "Inside its registered window the finite GPU supervisor accepts "
            "`python3 experiments/vram-scaling/session.py --pause` and `--resume`. "
            "A pause takes effect between checkpoints. A resume validates completed receipts and continues at the first missing cell.",
            "",
        ]
    )
    r.io_utils.atomic(d.ARTIFACT / "REPORT.md", "\n".join(lines).encode())
    print(
        summary["state"],
        len(units),
        "units",
        len(usable),
        "scaling timings",
        len(contrasts),
        "matched contrasts",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", action="store_true")
    write_outputs(parser.parse_args().closed)
