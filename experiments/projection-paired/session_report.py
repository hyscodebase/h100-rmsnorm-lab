"""Audit the five-hour session from closed raw records in both Git histories."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from statistics import median
import subprocess

import bookend
import evidence
import study
from tables import csv_bytes


WIDTH_DIR = "results/width-dispatch/raw"
REPO_URL = "https://github.com/hyscodebase/h100-rmsnorm-lab"
KST = timezone(timedelta(hours=9))


def timestamp(iso):
    value = datetime.fromisoformat(iso)
    if value.utcoffset() is None:
        raise ValueError("Every timestamp needs an explicit time zone.")
    return value.timestamp()


def iso_utc(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")


def kst(stamp):
    return datetime.fromtimestamp(stamp, KST).strftime("%H:%M:%S")


def width_records(revision, as_of):
    audit = json.loads(evidence.blob(revision, WIDTH_DIR + "/partial-audit.json"))
    for item in audit["checkpoint_results"]:
        path = item["raw_path"]
        data = evidence.blob(revision, path)
        raw = json.loads(data)
        if timestamp(raw["started_utc"]) < study.BEGIN or timestamp(raw["finished_utc"]) > as_of:
            continue
        receipt = f'{WIDTH_DIR}/attempts/{item["checkpoint"]}-{item["attempt_id"]}.json'
        attempt = json.loads(evidence.blob(revision, receipt))
        digest = evidence.sha(data)
        if (attempt["checkpoint_sha256"], attempt["producing_attempt_id"], attempt["checkpoint_status"]) != (
            digest, raw["producing_attempt_id"], "complete"
        ):
            raise ValueError(f"Width checkpoint differs from its completed receipt: {path}")
        periods, samples = [], []
        for phase in raw["sustained_phases"]:
            periods.append((timestamp(phase["phase_end_utc"]), phase["event_seconds"]))
            left, right = timestamp(phase["phase_start_utc"]), timestamp(phase["phase_end_utc"])
            for observation in phase["telemetry_samples"]:
                if observation.get("query_utc"):
                    query = timestamp(observation["query_utc"])
                    if left <= query <= right:
                        samples.append((query, observation["gpu_busy_percent"], observation["power_w"],
                                        observation["memory_used_mib"], observation["temperature_c"]))
        yield {
            "study": "width-dispatch", "unit": item["checkpoint"], "seed": raw["seed"],
            "width": raw["width"], "start_utc": raw["started_utc"], "end_utc": raw["finished_utc"],
            "benchmark_wall_s": raw["wall_seconds"], "periods": periods, "samples": samples,
            "latency_cuda_s": sum(v["graph_elapsed_us"] for v in raw["latency_intervals"]) / 1e6,
            "eligible_width_phases": sum(p["activity_telemetry_eligible"] for p in item["phases"].values()),
            "source_revision": raw["source_revision"], "raw_sha256": digest,
            "raw_link": f"{REPO_URL}/blob/{revision}/{path}",
        }


def projection_records(saved, late=False):
    for job, rec in saved.items():
        raw = rec["result"]
        periods, samples = [], []
        if job.is_timing:
            timing = raw["timing"]
            periods = [(timestamp(b["finished_utc"]), b["cuda_ms"] / 1000) for b in timing["blocks"]]
            for slot in timing["telemetry"]["slots"]:
                if slot["status"] == "sampled" and slot.get("block") is not None:
                    v = slot["values"]
                    samples.append((timestamp(slot["utc"]), v.get("gpu_busy_pct"), v.get("power_w"),
                                    v.get("vram_used_mib"), v.get("temperature_c")))
        folder = bookend.RECORDS if late else evidence.RECORDS
        path = folder / f"{job.key}.json"
        yield {
            "study": "projection-bookend" if late else "projection-" + job.kind,
            "unit": "late-" + job.key if late else job.key, "seed": job.seed, "width": job.width,
            "start_utc": raw["started_utc"], "end_utc": raw["finished_utc"],
            "benchmark_wall_s": raw["wall_seconds"], "periods": periods, "samples": samples,
            "latency_cuda_s": None, "eligible_width_phases": None,
            "source_revision": raw["code_revision"], "raw_sha256": evidence.sha(path.read_bytes()),
            "raw_link": str(path.relative_to(evidence.OUT)),
        }


def metrics(samples):
    def values(index):
        return [s[index] for s in samples if isinstance(s[index], (int, float)) and math.isfinite(s[index])]
    def statistic(index, summarize):
        series = values(index)
        return round(summarize(series), 3) if series else None
    return {
        "in_period_samples": len(samples), "median_gpu_busy_pct": statistic(1, median),
        "median_power_w": statistic(2, median), "peak_power_w": statistic(2, max),
        "peak_vram_mib": statistic(3, max), "peak_temp_c": statistic(4, max),
    }


def unit_row(unit):
    periods = unit["periods"]
    return {
        **{k: v for k, v in unit.items() if k not in ("samples", "periods")},
        "measured_periods": len(periods), "measured_cuda_s": sum(p[1] for p in periods),
        **metrics(unit["samples"]),
    }


def union_seconds(intervals):
    seconds, end = 0.0, -math.inf
    for left, right in sorted(intervals):
        seconds += max(0, right - max(end, left))
        end = max(end, right)
    return seconds


def resource_row(units, begin, end):
    intervals, events, samples = [], [], []
    completed = 0
    for unit in units:
        left, right = timestamp(unit["start_utc"]), timestamp(unit["end_utc"])
        if max(left, begin) < min(right, end):
            intervals.append((max(left, begin), min(right, end)))
        completed += begin < right <= end
        events.extend(seconds for at, seconds in unit["periods"] if begin < at <= end)
        samples.extend(s for s in unit["samples"] if begin < s[0] <= end)
    return {
        "start_utc": iso_utc(begin), "end_utc": iso_utc(end), "completed_units": completed,
        "benchmark_wall_s": union_seconds(intervals), "measured_periods": len(events),
        "measured_cuda_s": sum(events), **metrics(samples),
    }


def display(value, digits=1):
    return f"{value:,.{digits}f}" if value is not None else "—"


def round_rows(saved):
    """Compare both orders within the same process, retaining rows from archived controls."""
    for job, rec in saved.items():
        if not job.is_timing:
            continue
        variants = [(job.kind, rec["result"])]
        if job.is_historical:
            variants.insert(0, ("archived_original", evidence.historical(job)))
        for collection, raw in variants:
            blocks = raw["timing"]["blocks"]
            for round_id in sorted({block["round"] for block in blocks}):
                pair = sorted((b for b in blocks if b["round"] == round_id), key=lambda b: b["position"])
                rates = {b["backend"]: b["normalized_rows"] / b["wall_seconds"] for b in pair}
                if len(pair) != 2 or set(rates) != {study.chain.FUSED, study.chain.SPLIT}:
                    raise ValueError(f"Expected a split/fused pair in {job.key}, round {round_id}")
                fused, split = rates[study.chain.FUSED], rates[study.chain.SPLIT]
                yield {
                    "case": job.key, "collection": collection, "seed": job.seed, "width": job.width,
                    "round": round_id, "first_backend": pair[0]["backend"],
                    "fused_rows_per_second": fused, "split_rows_per_second": split,
                    "round_gain_percent": 100 * (fused / split - 1),
                    "registered_case_gain_percent": evidence.effect(raw),
                }


def write_report(output, units, width_revision, as_of, saved, late):
    rows = [unit_row(u) for u in units]
    rounds = list(round_rows(saved))
    hours = []
    for i in range(5):
        begin = study.BEGIN + 3600 * i
        if begin < as_of:
            hours.append(resource_row(units, begin, min(begin + 3600, as_of)))
    total = resource_row(units, study.BEGIN, as_of)
    summary = evidence.summarize(saved)
    counts = Counter(r["study"] for r in rows)
    cutoff = "Final" if as_of == study.END else "Interim"
    text = [
        "# H100 session, November 29, 2026", "",
        f"{cutoff} snapshot for {kst(study.BEGIN)}–{kst(as_of)} KST. "
        f"{len(rows)} accepted benchmark processes have a byte-matched closing receipt. "
        f"Their recorded process intervals cover {total['benchmark_wall_s']/60:.2f} minutes. "
        f"The measured throughput periods account for {total['measured_cuda_s']/60:.2f} CUDA-event minutes.",
        "", "## Collected data", "",
        "| Collection | Accepted units |", "|---|---:|",
    ]
    for name, label in [
        ("width-dispatch", "New width-dispatch checkpoints"),
        ("projection-historical-q", "Numerical qualifications on archived benchmark sources"),
        ("projection-historical", "Matched reruns of archived timing cases"),
        ("projection-qualify", "Numerical qualifications for common-seed measurements"),
        ("projection-paired", "New common-seed width measurements"),
        ("projection-bookend", "Late repeats of an earlier same-day control"),
    ]:
        text.append(f"| {label} | {counts[name]} |")
    text.extend(["", "## Matched comparisons", "",
                 "| Output width | Matched cases | Original median gain | Repeat median gain | Median paired change |",
                 "|---:|---:|---:|---:|---:|"])
    for width in study.HISTORY:
        pairs = [r for r in summary["rows"] if r["kind"] == "historical" and r["width"] == width]
        if pairs:
            old, new, diff = [median(r[k] for r in pairs) for k in ("original_gain_percent", "gain_percent", "gain_change_pp")]
            text.append(f"| {width:,} | {len(pairs)} | {old:+.3f}% | {new:+.3f}% | {diff:+.3f} pp |")
    text.extend(["",
        "The gain compares fused residual RMSNorm with the tuned split backend within each process. "
        "The historical repeats match inputs, kernel binaries, backend order and in-process NVML. "
        "The archived runs also used an auxiliary external device sampler. "
        "Date-to-date differences describe repeatability under these recorded conditions.",
        "", "| Output width | Fresh seeds measured | Median fused gain | Seeds at or above 1% |",
        "|---:|---:|---:|---:|"])
    for width in study.WIDTHS:
        gains = [r["gain_percent"] for r in summary["rows"] if r["kind"] == "paired" and r["width"] == width]
        if gains:
            text.append(f"| {width:,} | {len(gains)} | {median(gains):+.3f}% | {sum(g >= 1 for g in gains)}/{len(gains)} |")
    contrasts = summary["complete_seed_contrasts_pp"]
    if contrasts:
        text.extend(["", f"{len(contrasts)} complete six-width seeds contribute to the registered primary contrast. "
                     f"Median gain at 4,096 minus gain at 12,288 is {median(contrasts.values()):+.3f} pp. "
                     f"{sum(v > 0 for v in contrasts.values())}/{len(contrasts)} contrasts are positive. "
                     "The registered directional decision requires at least three complete seeds."])
    first_cycle = study.SEEDS[:len(study.WIDTHS)]
    if set(first_cycle).issubset(contrasts):
        positions, adjacent = Counter(), Counter()
        for seed in first_cycle:
            observed = sorted((timestamp(rec["result"]["started_utc"]), job.width)
                              for job, rec in saved.items() if job.kind == "paired" and job.seed == seed)
            order = [width for _, width in observed]
            positions.update(enumerate(order, start=1))
            adjacent.update(zip(order, order[1:]))
        text.extend(["", f"By actual benchmark start time, {sum(positions.values())} measurements in the first "
                     f"{len(first_cycle)} complete seeds covered {len(positions)}/{len(study.WIDTHS)**2} distinct "
                     f"width/position combinations. Their {sum(adjacent.values())} within-seed transitions "
                     f"covered {len(adjacent)}/{len(study.WIDTHS)*(len(study.WIDTHS)-1)} possible ordered pairs of consecutive widths."])
    paired = [r for r in rounds if r["collection"] == "paired"]
    if paired:
        keys = {r["case"] for r in paired}
        nonpositive_order = {r["case"] for r in paired if r["round_gain_percent"] <= 0}
        text.extend(["", f"In a descriptive order check, {len(keys - nonpositive_order)}/{len(keys)} fresh width/seed cases "
                     "had higher fused throughput in both individual backend orders. "
                     "Each case contributes two orders and one registered gain. "
                     "[Per-round rates, order and gains](order-check.csv)"])
    if late:
        text.extend(["", "### Late same-day checks", "",
                     "| Width | Seed | Early gain | Late gain | Change |",
                     "|---:|---:|---:|---:|---:|"])
        for job, rec in late.items():
            a, b = evidence.effect(saved[job]["result"]), evidence.effect(rec["result"])
            text.append(f"| {job.width:,} | {job.seed} | {a:+.3f}% | {b:+.3f}% | {b-a:+.3f} pp |")
        text.extend(["", "Each late process reused the earlier same-day control's source, input, backend order and numerical qualification. "
                     "These repeats contribute no additional independent seeds. [Absolute early and late rates](bookend/comparisons.csv)"])
    elif (bookend.OUT / "closure.json").exists():
        closure = json.loads((bookend.OUT / "closure.json").read_bytes())
        if timestamp(closure["primary_worker_exit_utc"]) <= as_of:
            text.extend(["", f"The primary worker exited with {closure['seconds_remaining']:.1f} seconds remaining. "
                         f"A new terminal control required {closure['minimum_seconds_for_new_control']} seconds, "
                         f"so the queue closed with {closure['submissions']} submissions. [Closure record](bookend/closure.json)"])
    text.extend(["", "## Observed device usage", "",
        "| Time (KST) | Completed units | Benchmark wall min | Timed CUDA min | In-period samples | Median GPU busy | Median / peak power W | Peak VRAM MiB | Peak °C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for h in [*hours, total]:
        label = "Session" if h is total else kst(timestamp(h["start_utc"])) + "–" + kst(timestamp(h["end_utc"]))
        text.append(f"| {label} | {h['completed_units']} | {h['benchmark_wall_s']/60:.2f} | {h['measured_cuda_s']/60:.2f} | "
                    f"{h['in_period_samples']:,} | {display(h['median_gpu_busy_pct'])} | {display(h['median_power_w'])} / "
                    f"{display(h['peak_power_w'])} | {display(h['peak_vram_mib'],0)} | {display(h['peak_temp_c'],0)} |")
    width_rows = [r for r in rows if r["study"] == "width-dispatch"]
    text.extend(["",
        "Benchmark wall time is the union of accepted remote process intervals, split at each hour boundary. "
        "It includes initialization and numerical checks. Each timed CUDA period belongs to the hour in which it finished. "
        "Projection periods count a coordinated eight-stream event once. Warm-ups, width pilots and setup are excluded from timed CUDA minutes. "
        "Width latency CUDA events are provided separately per unit. Original archived runs contribute no device time to this session.",
        "",
        f"{sum(r['eligible_width_phases'] for r in width_rows)}/{sum(r['measured_periods'] for r in width_rows)} "
        "new width-dispatch phases passed the preregistered activity-coverage check. "
        "Device statistics pool in-period nvidia-smi width queries and NVML projection slots at their observed times. "
        "Their sampling rates differ. Percent busy and power summarize those samples only.",
        "", "[Per-unit audit and SHA-256](session-units.csv) · [Hourly sources and metrics](session-hours.csv) · "
        "[Absolute throughput and paired gains](comparisons.csv) · [Backend periods](periods.csv) · "
        f"[Width-dispatch evidence]({REPO_URL}/blob/{width_revision}/results/width-dispatch/PROGRESS.md) · "
        "[Cumulative Korean portfolio PDF](../../output/pdf/H100_RMSNorm_연구누적기록.pdf) · "
        "[Download both comparison datasets, sources and original device samples](session-data.zip)",
        "", "Rebuild on CPU from this checkout with the width history available locally.", "",
        "~~~sh", f"python3 experiments/projection-paired/session_report.py --width-revision {width_revision} --as-of {iso_utc(as_of)}",
        "~~~", "", "The PDF uses Matplotlib, pypdf and Noto Sans KR. Its last three pages contain this comparison and the hourly data.",
        "", "~~~sh", f"python3 experiments/projection-paired/session_pdf.py --width-revision {width_revision}", "~~~", ""])
    output.mkdir(parents=True, exist_ok=True)
    (output / "SESSION.md").write_text("\n".join(text))
    if rows:
        (output / "session-units.csv").write_bytes(csv_bytes(tuple(rows[0]), rows))
    if rounds:
        (output / "order-check.csv").write_bytes(csv_bytes(tuple(rounds[0]), rounds))
    (output / "session-hours.csv").write_bytes(csv_bytes(tuple(total), hours))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width-revision", required=True, help="A Git commit containing the width audit and raw checkpoints.")
    parser.add_argument("--as-of", help="UTC or offset-aware ISO timestamp for an interim snapshot.")
    parser.add_argument("--output", type=Path, default=evidence.OUT)
    args = parser.parse_args()
    now = datetime.now(timezone.utc).timestamp()
    as_of = int(min(study.END, now, timestamp(args.as_of) if args.as_of else now))
    if as_of <= study.BEGIN:
        parser.error("The snapshot must follow the scheduled start.")
    revision = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                        args.width_revision + "^{commit}"], cwd=study.ROOT, text=True).strip()
    primary = evidence.checked_pin()
    all_saved = evidence.load_saved(primary)
    saved = {j: r for j, r in all_saved.items()
             if timestamp(r["result"]["finished_utc"]) <= as_of}
    late = {j: r for j, r in bookend.load_closed(all_saved, bookend.checked_revision(primary)).items()
            if timestamp(r["result"]["finished_utc"]) <= as_of}
    units = [*width_records(revision, as_of), *projection_records(saved), *projection_records(late, late=True)]
    units.sort(key=lambda u: timestamp(u["start_utc"]))
    print(json.dumps(write_report(args.output, units, revision, as_of, saved, late), indent=2))


if __name__ == "__main__":
    main()
