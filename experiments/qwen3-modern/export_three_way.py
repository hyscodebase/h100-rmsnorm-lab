"""Generate portable three-arm results from the final archive, or regenerate them from the public package.

Python 3.11+ and the standard library are sufficient. Raw export also imports three_way_report.py
and audit_results.py. Package reproduction uses only this script and analyze_three_way.py.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import statistics
import tarfile
import tempfile

import analyze_three_way as analysis


ARMS = ("native", "stock", "candidate")
CONTRASTS = tuple(f"{a}_vs_{b}" for a, b in analysis.CONTRASTS)
REPEAT_FIELDS = ("case", "seed", "arm", "repeat", "output_tokens", "wall_s", "result_sha256")
DIGEST_FIELDS = ("input_hash", "text_hash", "output_hash", "dolly_row_indices_sha256")
ARM_FIELDS = ("result_sha256", "timed_generations", "timed_output_tokens", "timed_wall_s", "timed_board_samples",
              "peak_board_memory_mib", "mean_board_gpu_util_pct", "mean_board_power_w")
TERMINAL_STATES = {"deadline", "paused", "schedule_exhausted", "requires_diagnosis"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def unique(items, label):
    matches = list(items)
    require(len(matches) == 1, f"Expected one {label}, found {len(matches)}")
    return matches[0]


def unpack(raw, dest):
    # The private archive can contain logs and machine paths. Only materialize audit inputs.
    with tarfile.open(raw, "r:*") as archive:
        seen = set()
        for item in archive:
            path = PurePosixPath(item.name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe archive member path")
            if not item.isfile():
                require(item.isdir(), f"Unexpected nonregular archive member {path.name}")
                continue
            if path.suffix not in (".json", ".csv") and not path.name.startswith("source-"):
                continue
            require(path not in seen, "Duplicate input in final archive")
            seen.add(path)
            target = dest.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    return unique((p.parent for p in dest.rglob("registration.json") if (p.parent / "cutoff-guard.json").is_file()),
                  "campaign registration with a cutoff guard")


def source_evidence(bundle, registration):
    source_hash = sha(bundle)
    require(source_hash == registration["source"], "Frozen source SHA-256 differs from registration")
    prefix = "experiments/qwen3-modern/"
    files = registration["files"]
    with tarfile.open(bundle, "r:*") as archive:
        entries = {}
        for item in archive:
            if not item.isfile():
                continue
            key = PurePosixPath(item.name).as_posix()
            if key.startswith(prefix):
                require(key not in entries, "Duplicate frozen source member")
                entries[key] = hashlib.sha256(archive.extractfile(item).read()).hexdigest()
    for name, expected in files.items():
        require(entries.get(prefix + name) == expected, f"Deployed {name} differs from registered bytes")
    plan_hash = entries.get(prefix + "THREE_WAY.md")
    require(plan_hash is not None, "Registered protocol missing from frozen source bundle")
    return source_hash, plan_hash


def guard_evidence(state, registration, status):
    guard = read(state / "cutoff-guard.json")
    require(status in TERMINAL_STATES, f"Coordinator has not closed ({status})")
    require(guard.get("state") == "cutoff_verified", "Post-cutoff guard observation is still pending")
    cutoff = datetime.fromisoformat(registration["cutoff_utc"])
    stamp = datetime.fromisoformat(guard["observed_utc"])
    require(stamp >= cutoff, "Independent observation predates the registered cutoff")
    gpu = guard["gpu"]
    require(gpu.get("returncode") == 0 and gpu.get("uuid") == registration["gpu"]
            and "H100" in gpu.get("name", "") and gpu.get("processes") == [], "Assigned H100 idle proof failed")
    return dict(observed_utc=stamp.isoformat(), compute_processes=0, gpu_model=gpu["name"],
                killed_worker_group_count=len(guard["killed_worker_groups"]))


def audited_package(raw, external_source, expected_raw, stage, temp):
    from three_way_report import build_report

    archive_hash = sha(raw)
    if expected_raw is not None:
        require(archive_hash == expected_raw.lower(), "Final archive differs from supplied SHA-256")
    state = unpack(raw, temp)
    registration = read(state / "registration.json")
    bundle = unique(temp.rglob("source-*.tar.gz"), "nested frozen source archive")
    source_hash, plan_hash = source_evidence(bundle, registration)
    if external_source is not None:
        require(sha(external_source) == source_hash, "Separate source archive differs from nested deployed source")
    audit = build_report(state)
    guard = guard_evidence(state, registration, audit["state"])
    summary = read(state / "summary.json")
    closed = Counter(read(p)["status"] for p in state.glob("units/*/receipt.json"))
    status = read(state / "status.json")
    require(summary["counts"] == status["counts"] == dict(closed) and
            summary["registered_triples"] == audit["registered_units"] and
            status["cutoff_utc"] == registration["cutoff_utc"], "Terminal receipt inventory differs from registration")
    require(audit["counts"].get("measured", 0) == closed["measured"], "Audited and recorded measured counts differ")

    # Export an allowlist. Never publish raw GPU IDs, filesystem paths, logs, or free-form failure text.
    compact = {k: audit[k] for k in ("state", "registered_units", "counts", "registration_sha256",
                                    "source", "cutoff_utc", "dataset_sha256", "gpu_uuid_sha256")}
    compact["registered_files"] = registration["files"]
    compact["all_complete"] = {"cases": {
        name: {k: cell[k] for k in ("seeds", "missing_seeds", "registered")}
        for name, cell in audit["all_complete"]["cases"].items()
    }}
    compact["excluded_units"] = [
        {"unit": r["unit"], "status": r["status"], "finished_arm_exits": len(r["exits"])}
        for r in audit["excluded_units"]
    ]
    compact["measured_units"] = []
    original_pairs = set()
    text_seeds = {}
    start_files = [read(p)["utc"] for p in state.glob("units/*/*.start.json")]
    exit_files = [read(p)["utc"] for p in state.glob("units/*/*.exit.json")]
    triples_fields = ("case", "seed", "model", "mode", "model_revision", "order", *DIGEST_FIELDS,
                      "rates_tok_per_s", "gains_pct")
    with (stage / "repeats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPEAT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in audit["measured_units"]:
            accepted = {k: row[k] for k in triples_fields}
            accepted["arms"] = {arm: {k: values[k] for k in ARM_FIELDS} for arm, values in row["arms"].items()}
            unit = state / "units" / f"{row['case']}-s{row['seed']}"
            provider = row["arms"]["native"]["native_provider"]
            original_pairs.add((provider["source_sha256"], provider["provider_file_sha256"]))
            texts = (row["text_hash"], row["dolly_row_indices_sha256"])
            require(text_seeds.setdefault(row["seed"], texts) == texts, "Common source texts differ across models/modes")
            for index, arm in enumerate(row["order"]):
                raw_arm = unit / f"{index:02d}-{arm}.json"
                result_sha = accepted["arms"][arm]["result_sha256"]
                require(sha(raw_arm) == result_sha, "Raw arm changed after its audit")
                record = read(raw_arm)
                for repeat, run in enumerate(record["periods"][0]["runs"]):
                    writer.writerow(dict(case=row["case"], seed=row["seed"], arm=arm, repeat=repeat,
                                         output_tokens=sum(run["output_lengths"]), wall_s=run["wall_s"],
                                         result_sha256=result_sha))
            compact["measured_units"].append(accepted)
    require(len(original_pairs) <= 1, "Native provider code changed across accepted triples")
    raw_provider = sorted(original_pairs)
    compact["evidence"] = dict(raw_archive_sha256=archive_hash, protocol_sha256=plan_hash,
                               repeats_sha256=sha(stage / "repeats.csv"), guard=guard,
                               original_provider_hashes=[dict(function_sha256=f, file_sha256=p) for f, p in raw_provider],
                               first_worker_start_utc=min(start_files, default=None), last_worker_exit_utc=max(exit_files, default=None))
    write_json(stage / "audit.json", compact)
    return compact


def write_triples(path, rows):
    cols = ["case", "seed", "model", "mode", "order", "input_sha256", "text_sha256", "output_sha256", "dolly_row_indices_sha256"]
    for arm in ARMS:
        cols.extend((arm + "_tokens_per_s", arm + "_result_sha256"))
    cols.extend(k + "_pct" for k in CONTRASTS)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            result = {k: row[k] for k in ("case", "seed", "model", "mode", "dolly_row_indices_sha256")}
            result.update(order=">".join(row["order"]), input_sha256=row["input_hash"],
                          text_sha256=row["text_hash"], output_sha256=row["output_hash"])
            for arm in ARMS:
                result[arm + "_tokens_per_s"] = row["rates_tok_per_s"][arm]
                result[arm + "_result_sha256"] = row["arms"][arm]["result_sha256"]
            writer.writerow({**result, **{k + "_pct": row["gains_pct"][k] for k in CONTRASTS}})


def signed(value):
    return f"{value:+.2f}" if isinstance(value, (int, float)) else "—"


def report_text(audit, medians):
    evidence = audit["evidence"]
    all_rows = audit["measured_units"]
    rows_by_context = defaultdict(dict)
    for r in all_rows:
        rows_by_context[r["model"], r["seed"]][r["mode"]] = r
    matched = [pair for pair in rows_by_context.values() if set(pair) == {"graph", "eager"} and
               all(pair["graph"][k] == pair["eager"][k] for k in analysis.INPUT_KEYS)]
    matching_outputs = sum(p["graph"]["output_hash"] == p["eager"]["output_hash"] for p in matched)
    cells = {(r["cohort"], r["model"], r["mode"], r["contrast"]): r for r in medians}
    primary = [r for r in all_rows if r["seed"] in analysis.PRIMARY]
    planned_primary = sum(r["registered_n"] for r in medians if r["cohort"] == "primary_9600_9611"
                          and r["mode"] != "graph_minus_eager" and r["contrast"] == "stock_vs_native")
    lines = ["# Native and routed fused residual RMSNorm in vLLM 0.34.0", "",
             "A uses the original vLLM C provider. B routes the same C provider through the eligibility wrapper. "
             "C routes eligible calls to the Triton candidate. A fresh engine served each arm on one H100. "
             "Every accepted triple used the same model, 512 ordered Dolly prompts, fixed 48-token outputs and "
             "eight synchronized timed generations per arm. Each ratio is a within-input throughput change.", "",
             "## Primary and time-limited cohorts", "",
             f"The registered primary cohort completed {len(primary)}/{planned_primary} triples for seeds "
             f"{analysis.PRIMARY.start}–{analysis.PRIMARY.stop - 1}. The extension uses later seeds. "
             "The primary endpoint is the B/A change. The table reports separate medians for each contrast. "
             "Extension denominators are schedule ceilings. Collection ended at the registered time limit.", "",
             "| Cohort | Model | Mode | Complete / registered | B/A | C/B | C/A |",
             "|---|---|---|---:|---:|---:|---:|"]
    for cohort, label in (("primary_9600_9611", "Primary"), ("extension_9612_onward", "Extension"), ("all_registered", "All")):
        for short, model in analysis.MODELS.items():
            for mode in ("eager", "graph"):
                trio = [cells[cohort, model, mode, k] for k in CONTRASTS]
                vals = [(signed(r["median"]) + "%") if r["n"] else "—" for r in trio]
                lines.append("| " + " | ".join([label, short, mode, f"{trio[0]['n']}/{trio[0]['registered_n']}", *vals]) + " |")
    lines += ["", "The paired Graph-minus-eager changes below use complete same-input pairs in the primary cohort. "
              "Intervals are pointwise order-statistic intervals for the median, conditional on independent draws from a common continuous distribution.", "",
              "| Model | Contrast | Matched seeds | Median change [interval], pp | Positive |",
              "|---|---|---:|---:|---:|"]
    for short, model in analysis.MODELS.items():
        for k in CONTRASTS:
            r = cells["primary_9600_9611", model, "graph_minus_eager", k]
            val = f"{signed(r['median'])} [{signed(r['median_ci_low'])}, {signed(r['median_ci_high'])}]" if r["n"] else "—"
            lines.append(f"| {short} | {k.replace('_vs_', ' / ')} | {r['n']} | {val} | {r['positive']} |")
    lines += ["", "Across modes, matching complete output hashes occurred in "
              f"{matching_outputs}/{len(matched)} accepted same-input model–seed pairs. All three implementations "
              "agreed within each accepted triple. A single differing token changes the whole-batch digest.", "",
              "## Observed throughput thresholds", "",
              "| Primary cohort | Mode | Contrast | At least −1% | At least +1% |", "|---|---|---|---:|---:|"]
    for short, model in analysis.MODELS.items():
        for mode in ("eager", "graph"):
            for k in CONTRASTS:
                vals = [u["gains_pct"][k] for u in primary if u["model"] == model and u["mode"] == mode]
                lines.append(f"| {short} | {mode} | {k.replace('_vs_', ' / ')} | {sum(x >= -1 for x in vals)}/{len(vals)} | "
                             f"{sum(x >= 1 for x in vals)}/{len(vals)} |")
    arms = [a for r in all_rows for a in r["arms"].values()]
    samples = sum(a["timed_board_samples"] for a in arms)
    resource = "There were no board telemetry samples inside accepted timed generations."
    if samples:
        def weighted(key):
            return sum(a[key] * a["timed_board_samples"] for a in arms if a["timed_board_samples"]) / samples
        peak = max(a["peak_board_memory_mib"] for a in arms if a["timed_board_samples"]) / 1024
        resource = (f"{samples:,} observations inside timed intervals yielded sample-weighted means of "
                    f"{weighted('mean_board_gpu_util_pct'):.1f}% board utilization and {weighted('mean_board_power_w'):.1f} W "
                    f"power, with a peak sampled allocation of {peak:.2f} GiB board memory.")
    counts = ", ".join(f"{n} {k}" for k, n in sorted(audit["counts"].items()))
    guard = evidence["guard"]
    lines += ["", "## Coverage and shutdown", "",
              f"{len(all_rows)} accepted triples contributed {sum(a['timed_generations'] for a in arms):,} timed generations and "
              f"{sum(a['timed_output_tokens'] for a in arms):,} output tokens. The terminal coordinator state was "
              f"`{audit['state']}`. The {audit['registered_units']} registered units comprise {counts}. "
              "The compact audit records missing seeds and partial units. Diagnostic workers outside the registered schedule "
              "are excluded.", "", resource, "",
              f"The registered cutoff was {audit['cutoff_utc']}. The independent NVML check found zero compute processes on "
              f"the assigned {guard['gpu_model']} at {guard['observed_utc']}. "
              "Timing covers offline prefill and decode. Differences between routes also include their invocation paths, "
              "and these measurements cannot attribute time solely to host dispatch or establish request-level latency.", "",
              "## Reproduction", "", "[Compact audit](audit.json) · [Per-triple rates](triples.csv) · "
              "[Per-generation times](repeats.csv) · [Median contrasts and intervals](median_contrasts.csv) · "
              "[Order strata](order_sensitivity.csv) · [Repeat sensitivity](repeat_sensitivity.csv)", "",
              "With Python 3.11 or later, run the exporter with `--from-package` pointing to this directory and "
              "`--output-dir` pointing to a new directory. This rebuilds the report and all tables from the compact audit "
              "and repeat ledger. The private raw evidence contains machine identifiers and paths. The original export "
              "audited that archive and verified its nested source against the registered checksums.", "",
              f"- Final raw archive SHA-256: `{evidence['raw_archive_sha256']}`",
              f"- Deployed source archive SHA-256: `{audit['source']}`",
              f"- Registered protocol SHA-256: `{evidence['protocol_sha256']}`",
              f"- Registration SHA-256: `{audit['registration_sha256']}`",
              f"- Repeat ledger SHA-256: `{evidence['repeats_sha256']}`"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--raw-archive", type=Path, help="Final archive containing one guarded state and its frozen source")
    inputs.add_argument("--evidence-root", type=Path, help="Directory containing exactly one final-*.tar.gz")
    inputs.add_argument("--from-package", type=Path, help="Public directory containing audit.json and repeats.csv")
    parser.add_argument("--source-archive", type=Path, help="Optionally cross-check a separate staged source archive")
    parser.add_argument("--raw-sha256", help="Optionally check independently recorded digest of the final archive")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.from_package and (args.raw_sha256 or args.source_archive):
        parser.error("Archive verification options require raw evidence")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as build, tempfile.TemporaryDirectory() as private:
        stage = Path(build)
        if args.from_package:
            for name in ("audit.json", "repeats.csv"):
                shutil.copyfile(args.from_package / name, stage / name)
            compact = read(stage / "audit.json")
        else:
            archive = args.raw_archive or unique(args.evidence_root.glob("final-*.tar.gz"), "final archive")
            compact = audited_package(archive, args.source_archive, args.raw_sha256, stage, Path(private))
        medians, orders = analysis.tables(compact)
        repeat_rows = analysis.repeat_csv_table(compact, stage / "repeats.csv")
        analysis.save(stage / "median_contrasts.csv", medians, list(medians[0]))
        analysis.save(stage / "order_sensitivity.csv", orders,
                      ["cohort", "model", "mode", "contrast", "unit", "arm_order_stratum", "n",
                       "positive", "zero", "negative", "median"])
        analysis.save(stage / "repeat_sensitivity.csv", repeat_rows, list(repeat_rows[0]))
        write_triples(stage / "triples.csv", compact["measured_units"])
        (stage / "REPORT.md").write_text(report_text(compact, medians), encoding="utf-8")
        for path in sorted(stage.iterdir()):
            path.replace(out / path.name)


if __name__ == "__main__":
    main()
