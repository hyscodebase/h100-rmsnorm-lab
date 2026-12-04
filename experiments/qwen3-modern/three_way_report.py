"""Audit a three-arm vLLM campaign. Run with STATE [--output report.json]."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

from audit_results import FIXTURES, digest, model_provenance, read, sha256_value, summary, timed_samples


ARMS = ("native", "stock", "candidate")
CONTRASTS = (
    ("stock", "native"), ("candidate", "stock"), ("candidate", "native"),
)
HASHES = ("input_hash", "output_hash", "text_hash", "dolly_row_indices_sha256")
MODEL_FIELDS = ("model_id", "model_revision", "rms_epsilon", "dataset_sha256", "text_chars")


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def check_route(row, spec, lengths):
    arm = row["arm"]
    graph = spec["lane"] == "graph"
    config = row["effective_config"]
    require(config["compilation_mode"] == "NONE" and config["enforce_eager"] == (not graph)
            and config["cudagraph_mode"] == ("FULL_DECODE_ONLY" if graph else "NONE")
            and config["fused_add_rms_norm_priority"][:1] == ["vllm_c"]
            and config["attention_backend"] == spec["attention_backend"], "engine configuration")
    q = row["qualification"]
    require(q["passed"] and q["seed"] == row["seed"] and q["rows"] == spec["requests"]
            and set(q["fixtures"]) == FIXTURES
            and all(v == {"activation": 0, "residual": 0} for v in q["fixtures"].values()),
            "BF16 qualification")
    if arm == "native":
        provider = row["native_provider"]
        stages = ("before_engine", "after_engine", "before_timing", "after_timing", "after_validation")
        require(provider["module"] == "vllm.kernels.vllm_c" and provider["qualname"] == "fused_add_rms_norm"
                and all(sha256_value(provider[k]) for k in ("source_sha256", "provider_file_sha256"))
                and provider["instrumentation"] == "sys.monitoring.CALL"
                and all(provider["checkpoints"].get(s) is True for s in stages), "original provider identity")
    if graph:
        cap = row["capture"]
        calls = (cap["captured_eligible_native_calls"] if arm == "native"
                 else cap[f"capture_{arm}_rows"].get(str(spec["requests"]), 0))
        require(calls > 0, "registered shape absent from capture")
    for label in ("before", "after"):
        check = row[label]
        require(check["output_hash"] == row["output_hash"] and check["output_lengths"] == lengths,
                f"{label} generation identity")
        replays = spec["output"] - 1 if graph else 0
        require(check["replays"] == check["matching_replays"] == replays, f"{label} graph replay")
        if graph:
            descriptor = {"requests": spec["requests"], "tokens": spec["requests"],
                          "uniform_tokens": 1, "calls": replays}
            require(check["replay_descriptors"] == [descriptor], f"{label} graph descriptors")
        elif arm == "candidate":
            require(check["candidate_calls"] == check["shadow_checked_calls"] > 0
                    and not any(check["shadow_mismatches"].values()), f"{label} eager candidate")
        elif arm == "stock":
            require(check["eligible_stock_calls"] > 0, f"{label} eager stock")
        elif arm == "native":
            require(check["native_fused_c_calls"] >= check["eligible_native_calls"] > 0,
                    f"{label} eager native provider")


def audit_unit(folder, receipt, work, registration, registration_hash):
    spec, seed, order = work["spec"], work["seed"], work["arm_order"]
    require(len(order) == 3 and set(order) == set(ARMS) and receipt["arm_order"] == order,
            "arm order")
    require(receipt["case"] == spec["name"] and receipt["seed"] == seed and
            all(sha256_value(receipt[k]) for k in HASHES) and
            all(receipt[k] == spec[k] for k in MODEL_FIELDS), "receipt identity")
    rates = {}
    arms = {}
    settings = []
    lengths = [spec["output"]] * spec["requests"]
    cutoff = datetime.fromisoformat(registration["cutoff_utc"])
    provenance = model_provenance(spec, registration["files"])
    for i, arm in enumerate(order):
        path = folder / f"{i:02d}-{arm}.json"
        endpoint = read(path.with_suffix(".exit.json"))
        sha = digest(path)
        require(endpoint["returncode"] == 0 and sha == endpoint["sha256"] == receipt["result_hashes"][arm],
                f"{arm} exit or checksum")
        row = read(path)
        expected = provenance.copy()
        if arm == "native":
            expected["worker_sha256"] = registration["files"]["native_worker.py"]
            expected["fixture_source_sha256"] = expected.pop("patch_sha256")
            del expected["patch_file"], expected["shared_patch_sha256"]
        require(row["status"] == "measured" and row["arm"] == arm and row["spec"] == spec
                and row["seed"] == seed and row["schedule_hash"] == registration_hash
                and row["source_id"] == registration["source"]
                and row["visible_devices"] == registration["gpu"]
                and all(row[k] == v for k, v in expected.items())
                and all(row[k] == receipt[k] for k in (*HASHES, *MODEL_FIELDS)), f"{arm} identity")
        prompt_lengths = row["prompt_lengths"]
        require(len(prompt_lengths) == spec["requests"] and all(type(n) is int and n > 0 for n in prompt_lengths)
                and sha256_value(row["model_config_sha256"]), f"{arm} prompt or model identity")
        stack = (row["vllm"], row["torch"], row["cuda"], row["gpu"])
        require(stack[:3] == ("0.34.0", "2.14.0+cu130", "13.0") and "H100" in stack[3], f"{arm} stack")
        settings.append((prompt_lengths, row["model_config_sha256"], stack, row["effective_config"]))
        check_route(row, spec, lengths)
        period, = row["periods"]
        runs = period["runs"]
        require(period["index"] == 0 and period["arm"] == arm and len(runs) == spec["repeats"], f"{arm} repeats")
        previous = datetime.fromisoformat(row["started_utc"])
        finish = datetime.fromisoformat(row["finished_utc"])
        require(finish <= cutoff, f"{arm} cutoff")
        for run in runs:
            start = datetime.fromisoformat(run["started_utc"])
            end = datetime.fromisoformat(run["finished_utc"])
            seconds = run["wall_s"]
            require(run["arm"] == arm and run["output_hash"] == receipt["output_hash"]
                    and run["output_lengths"] == lengths, f"{arm} timed output")
            require(previous <= start < end <= finish and math.isfinite(seconds) and seconds > 0
                    and abs((end - start).total_seconds() - seconds) < 0.01, f"{arm} timed interval")
            previous = end
        elapsed = sum(r["wall_s"] for r in runs)
        tokens = sum(lengths) * len(runs)
        rate = tokens / elapsed
        require(close(rate, period["output_tokens_per_s"]) and close(rate, receipt["rates"][arm]), f"{arm} rate")
        rates[arm] = rate
        samples = timed_samples(path.with_suffix(".csv"), row["periods"])
        arms[arm] = {"result_sha256": sha, "timed_generations": len(runs),
                     "timed_output_tokens": tokens, "timed_wall_s": elapsed, "timed_board_samples": len(samples),
                     "peak_board_memory_mib": max((p[0] for p in samples), default=None),
                     "mean_board_gpu_util_pct": statistics.fmean(p[1] for p in samples) if samples else None,
                     "mean_board_power_w": statistics.fmean(p[2] for p in samples) if samples else None}
        if arm == "native":
            arms[arm]["native_provider"] = row["native_provider"]
    require(settings[0] == settings[1] == settings[2], "cross-arm input, runtime or configuration")
    gains = {f"{a}_vs_{b}": 100 * (rates[a] / rates[b] - 1) for a, b in CONTRASTS}
    require(all(close(v, receipt["gains_pct"][k]) for k, v in gains.items()), "receipt contrasts")
    return {"case": spec["name"], "model": spec["model_id"], "mode": spec["lane"], "seed": seed,
            "order": order, **{k: receipt[k] for k in HASHES}, "model_revision": spec["model_revision"],
            "rates_tok_per_s": rates, "gains_pct": gains, "arms": arms}


def summarize_cohort(worklist, data):
    grouped = defaultdict(list)
    for work in worklist:
        grouped[work["spec"]["name"]].append(work["seed"])
    cells = {}
    matched = defaultdict(lambda: defaultdict(dict))
    for row in data:
        matched[row["model"]][row["seed"]][row["mode"]] = row
    for case, registered in grouped.items():
        rows = [r for r in data if r["case"] == case]
        seeds = {r["seed"] for r in rows}
        contrasts = {}
        for a, b in CONTRASTS:
            key = f"{a}_vs_{b}"
            values = [r["gains_pct"][key] for r in rows]
            contrasts[key] = {**summary(values), "at_least_minus_1pct": sum(v >= -1 for v in values),
                              "at_least_plus_1pct": sum(v >= 1 for v in values)}
        cells[case] = {"registered": len(registered), "seeds": sorted(seeds),
                       "missing_seeds": sorted(set(registered) - seeds), "gains_pct": contrasts}
    paired = {}
    for model in sorted({w["spec"]["model_id"] for w in worklist}):
        both = {s: m for s, m in matched[model].items() if "eager" in m and "graph" in m}
        same = {s: m for s, m in both.items() if all(m["eager"][k] == m["graph"][k] for k in
                                                     ("input_hash", "text_hash", "dolly_row_indices_sha256"))}
        changes = {}
        for a, b in CONTRASTS:
            key = f"{a}_vs_{b}"
            by_seed = {s: m["graph"]["gains_pct"][key] - m["eager"]["gains_pct"][key] for s, m in same.items()}
            changes[key] = {**summary(list(by_seed.values())), "by_seed": by_seed}
        paired[model] = {"paired_input_seeds": sorted(same), "input_disagreement_seeds": sorted(set(both) - same.keys()),
                         "cross_mode_output_disagreement_seeds": sorted(s for s, m in same.items()
                             if m["eager"]["output_hash"] != m["graph"]["output_hash"]),
                         "graph_minus_eager_pct_points": changes}
    return {"cases": cells, "mode_comparisons": paired}


def build_report(root):
    registration_path = root / "registration.json"
    registration = read(registration_path)
    registration_hash = digest(registration_path)
    status_path = root / "status.json"
    status = read(status_path) if status_path.exists() else {}
    state = status.get("state")
    data = []
    excluded = []
    counts = Counter()
    seen = set()
    for work in registration["work"]:
        spec, seed = work["spec"], work["seed"]
        name = f"{spec['name']}-s{seed}"
        require(name not in seen, f"duplicate registered unit {name}")
        seen.add(name)
        folder = root / "units" / name
        receipt_path = folder / "receipt.json"
        receipt = read(receipt_path) if receipt_path.is_file() else {}
        outcome = receipt.get("status")
        if outcome != "measured":
            exits = [p.name for p in sorted(folder.glob("*.exit.json"))]
            if not outcome:
                outcome = "partial" if folder.is_dir() and any(folder.iterdir()) else "not_started"
            counts[outcome] += 1
            excluded.append({"unit": name, "status": outcome, "exits": exits, "reason": receipt.get("reason")})
            continue
        try:
            row = audit_unit(folder, receipt, work, registration, registration_hash)
        except (OSError, KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{name}: {error}") from error
        counts["measured"] += 1
        data.append(row)
    extras = [p.parent.name for p in (root / "units").glob("*/receipt.json") if p.parent.name not in seen]
    require(not extras, "unregistered receipt present")
    primary = range(9600, 9612)
    return {"registration_sha256": registration_hash, "source": registration["source"],
            "registered_files": registration["files"], "cutoff_utc": registration["cutoff_utc"],
            "gpu_uuid_sha256": hashlib.sha256(registration["gpu"].encode()).hexdigest(),
            "dataset_sha256": registration["dataset_sha256"],
            "state": state, "registered_units": len(seen), "counts": dict(counts),
            "primary_9600_9611": summarize_cohort([w for w in registration["work"] if w["seed"] in primary],
                                                  [r for r in data if r["seed"] in primary]),
            "all_complete": summarize_cohort(registration["work"], data),
            "measured_units": data, "excluded_units": excluded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(build_report(args.state), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
