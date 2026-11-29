"""Write one row per paired comparison and one row per original measurement period."""

import csv
import io
from pathlib import Path
import statistics

import evidence
import study


def csv_bytes(columns, rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def comparison_table(data):
    columns = (
        "key",
        "kind",
        "seed",
        "width",
        "split_rows_per_second",
        "fused_rows_per_second",
        "gain_percent",
        "original_split_rows_per_second",
        "original_fused_rows_per_second",
        "original_gain_percent",
        "gain_change_pp",
        "new_record",
    )
    rows = [{**row, "new_record": f"raw/records/{row['key']}.json"} for row in data["rows"]]
    return csv_bytes(columns, rows)


def period_table(saved):
    columns = (
        "case",
        "collection",
        "source_revision",
        "seed",
        "rows",
        "hidden_width",
        "downstream_width",
        "backend",
        "round",
        "position",
        "minimum_period_s",
        "started_utc",
        "finished_utc",
        "wall_seconds",
        "coordinated_cuda_seconds",
        "completed_graphs",
        "normalized_rows",
        "rows_per_second",
        "warmup_seconds",
        "measured_nvml_samples",
        "median_sampled_power_w",
        "peak_sampled_vram_mib",
        "raw_file",
    )
    rows = []
    for job, record in saved.items():
        if not job.is_timing:
            continue
        cases = [(job.kind, record["result"], f"raw/records/{job.key}.json")]
        if job.is_historical:
            old_path = study.historical_path(job).relative_to(study.ROOT)
            cases.insert(0, ("archived_original", evidence.historical(job), str(Path("../..") / old_path)))
        for collection, raw, path in cases:
            timing = raw["timing"]
            for block in timing["blocks"]:
                samples = [
                    s["values"]
                    for s in timing["telemetry"]["slots"]
                    if s["status"] == "sampled" and s.get("block") == block["id"]
                ]
                power = [s["power_w"] for s in samples if s.get("power_w") is not None]
                memory = [s["vram_used_mib"] for s in samples if s.get("vram_used_mib") is not None]
                rows.append(
                    dict(
                        case=job.key,
                        collection=collection,
                        source_revision=raw["code_revision"],
                        seed=job.seed,
                        rows=raw["rows"],
                        hidden_width=raw["width"],
                        downstream_width=job.width,
                        backend=block["backend"],
                        round=block["round"],
                        position=block["position"],
                        minimum_period_s=study.workload(job).period_s,
                        started_utc=block["started_utc"],
                        finished_utc=block["finished_utc"],
                        wall_seconds=block["wall_seconds"],
                        coordinated_cuda_seconds=block["cuda_ms"] / 1000,
                        completed_graphs=block["completed_graphs"],
                        normalized_rows=block["normalized_rows"],
                        rows_per_second=block["normalized_rows"] / block["wall_seconds"],
                        warmup_seconds=block["warmup"]["wall_seconds"],
                        measured_nvml_samples=len(samples),
                        median_sampled_power_w=statistics.median(power) if power else "",
                        peak_sampled_vram_mib=max(memory) if memory else "",
                        raw_file=path,
                    )
                )
    return csv_bytes(columns, rows)
