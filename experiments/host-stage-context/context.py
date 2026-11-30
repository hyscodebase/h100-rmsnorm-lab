"""Rebuild post-hoc host-stage aggregates from immutable replay-strategy records."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "results/replay-strategy/raw/records"
DESTINATION = ROOT / "results/host-stage-context"
DATA_COMMIT = "e42a215c1ef13e92616a94ae8d30d68ac6d2784f"
CONTROLLER_REVISION = "9a50b122c4c4103add0bb058f26e3814b30c383f"
WORKLOAD_REVISION = "86988d5a23eba930d29f92610b1b46c10fff9508"
INSTRUMENTATION_REVISION = "b233e92c1adfd95905c7e3cee84623ef7d4253e2"
SEEDS = (6301, 6302, 6303)
SHAPES = (1536, 3328)
REPLAYS = (1, 8, 32)
BACKENDS = ("triton_two_kernel_add_8192", "triton_8warps_out_of_place")
STAGES = (
    "prefix", "begin_record", "enqueue", "end_record", "synchronize",
    "elapsed_query", "suffix",
)
TICKS = (
    "call_start_ns", "body_start_ns", "after_begin_ns", "after_enqueue_ns",
    "after_end_record_ns", "after_sync_ns", "after_elapsed_ns", "call_end_ns",
)
CSV_FIELDS = (
    "rows", "width", "replays_per_stream", "backend", "backend_label", "seeds",
    "measured_calls", "normalized_rows", "total_thread_cpu_seconds",
    "thread_cpu_ns_per_normalized_row", "total_call_wall_seconds",
    *(f"{stage}_wall_seconds" for stage in STAGES),
    *(f"{stage}_wall_fraction" for stage in STAGES),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def expected_keys():
    return {
        f"r{rows}-w4096-s{seed}-r{replays}"
        for rows in SHAPES for seed in SEEDS for replays in REPLAYS
    }


def load_raw():
    input_hashes = {}
    records = {}
    for key in sorted(expected_keys()):
        relative = f"{SOURCE}/{key}.json"
        path = ROOT / relative
        data = path.read_bytes()
        pinned = subprocess.check_output(
            ["git", "show", f"{DATA_COMMIT}:{relative}"], cwd=ROOT,
        )
        if data != pinned:
            raise ValueError("Raw record differs from immutable publication: " + key)
        record = json.loads(data)
        if (record.get("key") != key or record.get("status") != "measured"
                or record.get("exit_code") != 0
                or record.get("campaign_revision") != CONTROLLER_REVISION
                or record.get("revision") != WORKLOAD_REVISION):
            raise ValueError("Unexpected replay timing record identity: " + key)
        result = record["result"]
        rows, seed, replays = result["rows"], result["seed"], int(record["mode"][1:])
        if (rows not in SHAPES or seed not in SEEDS
                or result["width"] != 4096 or result["gate_passed"] is not True
                or result["code_revision"] != WORKLOAD_REVISION
                or result["replay_contract"]["replays_per_stream_per_burst"] != replays):
            raise ValueError("Raw replay result does not match its registered key: " + key)
        input_hashes[relative] = sha(data)
        records[key] = record
    if set(records) != expected_keys():
        raise ValueError("Replay data does not contain the exact 18 timing records")
    return records, input_hashes


def aggregate(records):
    groups = {}
    fingerprints = {}
    source_manifests, assets, environments = set(), set(), set()
    for key, record in records.items():
        result = record["result"]
        rows, seed, replays = result["rows"], result["seed"], int(record["mode"][1:])
        source_manifests.add(sha(canonical(result["source_sha256"])))
        assets.add(sha(canonical(result["asset"])))
        environments.add(sha(canonical(result["environment"])))
        fingerprint = canonical(result["numerical"]["source_fingerprints"])
        identity = (rows, seed)
        fingerprints.setdefault(identity, set()).add(sha(fingerprint))
        timing = result["timing"]
        windows = result["diagnostics"]["windows"]
        if result["diagnostics"]["mode"] != "instrumented" or len(windows) != 8:
            raise ValueError("Unexpected diagnostic profile/window count: " + key)
        blocks = timing["blocks"]
        if len(blocks) != 4:
            raise ValueError("Unexpected measured period count: " + key)
        work = result["replay_contract"]
        if (work["streams"] != 8 or work["pairs_per_graph"] != 32
                or work["normalized_rows_per_burst"] != 8 * replays * 32 * rows):
            raise ValueError("Recorded replay work contract differs: " + key)
        for index, window in enumerate(windows):
            kind = "warmup" if index % 2 == 0 else "measured"
            block = blocks[index // 2]
            if block["backend"] not in BACKENDS:
                raise ValueError("Unregistered backend in timing block: " + key)
            expected = block["warmup"] if kind == "warmup" else block
            if (window["kind"] != kind or window["sequence"] != index
                    or any(window[field] != expected[field]
                           for field in ("wall_seconds", "cuda_ms", "normalized_rows"))):
                raise ValueError("Diagnostic window differs from scientific timing: " + key)
            if kind == "warmup":
                continue
            if len(window["trace"]) != len(expected["bursts"]):
                raise ValueError("Measured trace does not cover every burst: " + key)
            group_key = (rows, replays, block["backend"])
            group = groups.setdefault(group_key, {
                "rows": rows, "width": 4096, "replays_per_stream": replays,
                "backend": block["backend"],
                "backend_label": "split" if block["backend"] == BACKENDS[0] else "fused",
                "seeds": set(), "measured_calls": 0, "normalized_rows": 0,
                "thread_cpu_ns": 0, "call_wall_ns": 0,
                "stage_wall_ns": {stage: 0 for stage in STAGES},
            })
            group["seeds"].add(seed)
            if block["normalized_rows"] != len(expected["bursts"]) * work["normalized_rows_per_burst"]:
                raise ValueError("Measured period normalized rows differ from actual bursts: " + key)
            graphs = len(expected["bursts"]) * work["cuda_graph_launches_per_burst"]
            if block["attempted_graphs"] != graphs or block["completed_graphs"] != graphs:
                raise ValueError("Measured period graph count differs from burst work: " + key)
            group["normalized_rows"] += block["normalized_rows"]
            for call, burst in zip(window["trace"], expected["bursts"], strict=True):
                ticks = [call[name] for name in TICKS]
                if (any(type(tick) is not int for tick in ticks) or ticks != sorted(ticks)
                        or type(call["thread_cpu_ns"]) is not int or call["thread_cpu_ns"] < 0
                        or call["repeats"] != replays or call["cuda_ms"] != burst["cuda_ms"]):
                    raise ValueError("Invalid measured burst trace: " + key)
                durations = [right - left for left, right in zip(ticks, ticks[1:])]
                if sum(durations) != ticks[-1] - ticks[0]:
                    raise ValueError("Stage durations do not partition call wall: " + key)
                group["measured_calls"] += 1
                group["thread_cpu_ns"] += call["thread_cpu_ns"]
                group["call_wall_ns"] += ticks[-1] - ticks[0]
                for stage, duration in zip(STAGES, durations, strict=True):
                    group["stage_wall_ns"][stage] += duration
    if any(len(value) != 1 for value in fingerprints.values()):
        raise ValueError("Immutable input fingerprints vary across R within a shape/seed")
    if len(source_manifests) != 1 or len(assets) != 1 or len(environments) != 1:
        raise ValueError("Replay timing records differ in source, binary or environment identity")
    if len(groups) != 12 or any(group["seeds"] != set(SEEDS) for group in groups.values()):
        raise ValueError("Aggregates do not cover all 12 shape/R/backend groups and three seeds")

    output = []
    for key in sorted(groups):
        group = groups[key]
        wall_ns = group.pop("call_wall_ns")
        cpu_ns = group.pop("thread_cpu_ns")
        group["seeds"] = ";".join(str(seed) for seed in sorted(group["seeds"]))
        group["total_thread_cpu_seconds"] = cpu_ns / 1e9
        group["thread_cpu_ns_per_normalized_row"] = cpu_ns / group["normalized_rows"]
        group["total_call_wall_seconds"] = wall_ns / 1e9
        stages = group.pop("stage_wall_ns")
        for stage in STAGES:
            group[f"{stage}_wall_seconds"] = stages[stage] / 1e9
            group[f"{stage}_wall_fraction"] = stages[stage] / wall_ns
        output.append(group)
    return output


def render_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def build():
    records, input_hashes = load_raw()
    rows = aggregate(records)
    stages = render_csv(rows)
    script_relative = str(Path(__file__).resolve().relative_to(ROOT))
    script_hash = sha(Path(__file__).read_bytes())
    summary = {
        "analysis": "posthoc_descriptive_context",
        "data_publication_commit": DATA_COMMIT,
        "measurement_controller_revision": CONTROLLER_REVISION,
        "workload_revision": WORKLOAD_REVISION,
        "instrumentation_revision": INSTRUMENTATION_REVISION,
        "input_records": 18,
        "aggregated_groups": 12,
        "seeds": list(SEEDS),
        "aggregation": {
            "cpu": "sum of measured instrumented-burst thread CPU ns divided by actual normalized rows",
            "stage_wall_fraction": "sum of stage wall ns divided by sum of instrumented call wall ns",
            "windows": "measured only; warmups and qualifications excluded",
        },
        "stage_order": list(STAGES),
        "analysis_script": {"path": script_relative, "sha256": script_hash},
        "limitations": [
            "No per-stage CPU measurements are present.",
            "Wall durations may overlap device execution and do not establish driver or scheduler causes.",
            "R changes burst calls per normalized row and grouping; these results do not isolate queue depth.",
            "This is post-hoc context from the earlier replay study, not the ongoing native factorial outcome.",
        ],
        "input_sha256": input_hashes,
        "groups": rows,
    }
    summary_bytes = canonical(summary)
    source_hashes_bytes = canonical({
        "data_publication_commit": DATA_COMMIT,
        "analysis_script": {"path": script_relative, "sha256": script_hash},
        "records": input_hashes,
    })
    generated = {
        "stages.csv": stages,
        "summary.json": summary_bytes,
        "source-hashes.json": source_hashes_bytes,
    }
    checksums = "".join(f"{sha(data)}  {name}\n" for name, data in sorted(generated.items())).encode()
    generated["SHA256SUMS"] = checksums
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute and compare without writing")
    args = parser.parse_args()
    generated = build()
    if args.verify:
        mismatches = [name for name, data in generated.items()
                      if not (DESTINATION / name).is_file()
                      or (DESTINATION / name).read_bytes() != data]
        if mismatches:
            raise ValueError("Derived context exports differ or are missing: " + ", ".join(mismatches))
        print("verified", len(generated), "post-hoc context files from 18 pinned raw records")
        return
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, data in generated.items():
        (DESTINATION / name).write_bytes(data)
    print("wrote", len(generated), "post-hoc context files from 18 pinned raw records")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
        print("host-stage context refused: " + str(error), file=sys.stderr)
        raise SystemExit(2)
