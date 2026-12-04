"""Recompute checkpointed kernel comparisons from closed worker records."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DOLLY_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
TRANSFER_MODELS = {
    "Qwen/Qwen3-8B": (MODEL_REVISION, 1e-6, "modern_patch.py"),
    "mistralai/Mistral-7B-Instruct-v0.3": ("c170c708c41dac9275d15a8fff4eca08d52bab71", 1e-5, "transfer_patch.py"),
}
SHARED_TEXT_FIELDS = ("dataset_sha256", "dolly_row_indices_sha256", "text_hash")
FIXTURES = {"random", "zero_rows", "cancellation", "tiny", "bf16_ties",
            "bf16_denominator_tie", "weight_rounding", "signed_zero"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha256_value(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def model_provenance(spec, files):
    if "model_id" not in spec:
        return {"model_revision": MODEL_REVISION, "worker_sha256": files["worker.py"],
                "patch_sha256": files["modern_patch.py"]}
    model_id = spec["model_id"]
    revision, epsilon, patch = TRANSFER_MODELS[model_id]
    if (spec["model_revision"] != revision or spec["rms_epsilon"] != epsilon
            or spec["workload"] != "dolly" or spec["text_chars"] != 160
            or spec.get("dataset_sha256", DOLLY_SHA256) != DOLLY_SHA256):
        raise ValueError(f"Invalid transfer registration: {spec['name']}")
    return {
        "model_id": model_id, "model_revision": revision, "rms_epsilon": epsilon, "text_chars": 160,
        "dataset": "databricks/databricks-dolly-15k", "dataset_revision": DOLLY_REVISION,
        "dataset_sha256": DOLLY_SHA256, "worker_sha256": files["transfer_worker.py"],
        "patch_file": patch, "patch_sha256": files[patch], "shared_worker_sha256": files["worker.py"],
        "shared_patch_sha256": files["modern_patch.py"],
    }


def timed_samples(csv_path, periods):
    if not csv_path.is_file():
        return []
    intervals = [(datetime.fromisoformat(run["started_utc"]), datetime.fromisoformat(run["finished_utc"]))
                 for period in periods for run in period["runs"]]
    observations = []
    with csv_path.open(newline="") as handle:
        for row in csv.reader(handle):
            try:
                stamp = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                sample = tuple(float(row[index].strip().split()[0]) for index in (3, 4, 6))
            except (IndexError, ValueError):
                continue
            if any(start <= stamp <= finish for start, finish in intervals):
                observations.append(sample)
    return observations


def audit_pair(path, receipt, spec, provenance, cutoff):
    records = {}
    samples = []
    expected_order = ["stock", "candidate"] if receipt["seed"] % 2 == 0 else ["candidate", "stock"]
    if receipt["arm_order"] != expected_order:
        raise ValueError(f"Unexpected arm order for {path}")
    rows, output = spec["requests"], spec["output"]
    lengths = [output] * rows
    graph = spec["lane"] == "graph"
    transfer = "model_id" in spec
    if transfer and (
        any(receipt.get(field) != provenance[field]
            for field in ("model_id", "model_revision", "rms_epsilon", "text_chars", "dataset_sha256"))
        or not all(sha256_value(receipt.get(field)) for field in SHARED_TEXT_FIELDS)
    ):
        raise ValueError(f"Invalid transfer receipt provenance for {path}")
    input_evidence = []
    for index, arm in enumerate(receipt["arm_order"]):
        result = path.parent / f"{index:02d}-{arm}.json"
        exit_record = read(result.with_suffix(".exit.json"))
        if exit_record["returncode"] != 0 or digest(result) != receipt["result_hashes"][arm]:
            raise ValueError(f"Invalid exit or result digest for {result}")
        if exit_record["sha256"] != receipt["result_hashes"][arm]:
            raise ValueError(f"Exit digest differs for {result}")
        row = read(result)
        if (row["status"] != "measured" or row["arm"] != arm or row["seed"] != receipt["seed"]
                or row["spec"] != spec or any(row[key] != value for key, value in provenance.items())
                or (row["vllm"], row["torch"], row["cuda"]) != ("0.34.0", "2.14.0+cu130", "13.0")
                or "H100" not in row["gpu"]):
            raise ValueError(f"Unexpected result identity for {result}")
        prompt_lengths = row["prompt_lengths"]
        if (len(prompt_lengths) != rows or any(type(length) is not int or length <= 0 for length in prompt_lengths)
                or (spec["workload"] == "token" and prompt_lengths != [spec["prompt"]] * rows)):
            raise ValueError(f"Unexpected prompt token lengths for {result}")
        if transfer:
            if (any(row[field] != receipt[field] for field in SHARED_TEXT_FIELDS)
                    or not sha256_value(row.get("model_config_sha256"))
                    or sum(prompt_lengths) > row["effective_config"]["max_num_batched_tokens"]):
                raise ValueError(f"Invalid transfer input identity or capacity for {result}")
            input_evidence.append((prompt_lengths, row["model_config_sha256"]))
        qualification = row["qualification"]
        if (not qualification["passed"] or qualification["rows"] != rows
                or qualification["seed"] != receipt["seed"] or set(qualification["fixtures"]) != FIXTURES
                or any(counts != {"activation": 0, "residual": 0} for counts in qualification["fixtures"].values())):
            raise ValueError(f"Invalid BF16 qualification for {result}")
        if any(row[field] != receipt[field] for field in ("input_hash", "output_hash")):
            raise ValueError(f"Cross-arm input or output mismatch for {result}")
        config = row["effective_config"]
        if (config["cudagraph_mode"] != ("FULL_DECODE_ONLY" if graph else "NONE")
                or config["compilation_mode"] != "NONE" or config["enforce_eager"] != (not graph)
                or config["fused_add_rms_norm_priority"][:1] != ["vllm_c"]
                or config["attention_backend"] != spec["attention_backend"]
                or (graph and config["cudagraph_capture_sizes"] != [rows])):
            raise ValueError(f"Unexpected execution mode for {result}")
        for stage in ("before", "after"):
            check = row[stage]
            if (check["output_hash"] != row["output_hash"] or check["output_lengths"] != lengths
                    or any(check["shadow_mismatches"].values())):
                raise ValueError(f"Invalid {stage} correctness check for {result}")
            if graph:
                descriptor = {"calls": output - 1, "requests": rows, "tokens": rows, "uniform_tokens": 1}
                if (not row["capture"][f"capture_{arm}_rows"].get(str(rows))
                        or check["matching_replays"] != check["replays"] or check["replays"] != output - 1
                        or check["replay_descriptors"] != [descriptor]):
                    raise ValueError(f"Invalid graph capture or replay for {result}")
            elif (check["replays"] or (arm == "stock" and check["eligible_stock_calls"] <= 0)
                  or (arm == "candidate" and not check["candidate_calls"] == check["shadow_checked_calls"] > 0)):
                raise ValueError(f"Invalid eager dispatch or model-input shadow check for {result}")
        if len(row["periods"]) != 1:
            raise ValueError(f"Expected one timed period for {result}")
        period = row["periods"][0]
        if period["index"] != 0 or period["arm"] != arm or len(period["runs"]) != spec["repeats"]:
            raise ValueError(f"Timing period differs from registration for {result}")
        previous = datetime.fromisoformat(row["started_utc"])
        finished = min(cutoff, datetime.fromisoformat(row["finished_utc"]))
        for run in period["runs"]:
            if run["arm"] != arm or run["output_hash"] != row["output_hash"] or run["output_lengths"] != lengths:
                raise ValueError(f"Timed generation failed equality in {result}")
            start = datetime.fromisoformat(run["started_utc"])
            end = datetime.fromisoformat(run["finished_utc"])
            elapsed = run["wall_s"]
            if (not math.isfinite(elapsed) or elapsed <= 0 or not previous <= start < end <= finished
                    or abs((end - start).total_seconds() - elapsed) > 0.01):
                raise ValueError(f"Invalid timed generation interval for {result}")
            previous = end
        elapsed = sum(run["wall_s"] for run in period["runs"])
        rate = spec["repeats"] * rows * output / elapsed
        if any(not math.isclose(rate, recorded_rate, rel_tol=1e-10)
               for recorded_rate in (period["output_tokens_per_s"], receipt["rates"][arm])):
            raise ValueError(f"Rate does not reconstruct for {result}")
        records[arm] = rate
        samples.extend(timed_samples(result.with_suffix(".csv"), row["periods"]))
    if transfer and input_evidence[0] != input_evidence[1]:
        raise ValueError(f"Stock and candidate input details differ for {path}")
    gain = 100 * (records["candidate"] / records["stock"] - 1)
    if not math.isclose(gain, receipt["gain_pct"], rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Published gain does not reconstruct for {path}")
    return gain, samples


def summary(values):
    return {"n": len(values), "median": statistics.median(values) if values else None,
            "range": [min(values), max(values)] if values else None}


def audit(root):
    if not root.is_dir():
        raise ValueError(f"Run directory not found: {root}")
    counts = Counter()
    cases = defaultdict(dict)
    observations = []
    work = Counter()
    transfer_inputs = {}
    receipts = sorted(root.glob("units/*/receipt.json"))
    registration_path = root / "registration.json"
    if receipts or registration_path.exists():
        registration = read(registration_path)
        cutoff = datetime.fromisoformat(registration["cutoff_utc"])
        specifications = {(row["spec"]["name"], row["seed"]): row["spec"] for row in registration["work"]}
        provenance = {
            "schedule_hash": digest(registration_path),
            "source_id": registration["source"],
        }
    seen = set()
    for path in receipts:
        receipt = read(path)
        key = (receipt["case"], receipt["seed"])
        if key in seen or key not in specifications or path.parent.name != f"{key[0]}-s{key[1]}":
            raise ValueError(f"Unexpected or duplicate unit receipt: {path}")
        seen.add(key)
        counts[receipt["status"]] += 1
        if receipt["status"] == "measured":
            spec = specifications[key]
            model_evidence = model_provenance(spec, registration["files"])
            gain, samples = audit_pair(path, receipt, spec, {**provenance, **model_evidence}, cutoff)
            cases[receipt["case"]][receipt["seed"]] = (gain, receipt)
            observations.extend(samples)
            if "model_id" in spec:
                workload = f'decode-{spec["requests"]}-c{spec["text_chars"]}-o{spec["output"]}'
                text_keys = tuple(receipt[field] for field in SHARED_TEXT_FIELDS)
                match = transfer_inputs.setdefault((workload, receipt["seed"]), (text_keys, defaultdict(set)))
                if text_keys != match[0] or spec["lane"] in match[1][spec["model_id"]]:
                    raise ValueError(f"Shared Dolly text differs or model mode was duplicated for {path}")
                match[1][spec["model_id"]].add(spec["lane"])
            work[f'{spec["lane"]}_arms'] += 2
            work["timed_generations"] += 2 * spec["repeats"]
            work["generated_tokens"] += 2 * spec["repeats"] * spec["requests"] * spec["output"]
    mode_comparisons = {}
    for case, eager in cases.items():
        if not case.startswith("eager-"):
            continue
        workload = case.removeprefix("eager-")
        graph = cases.get(f"graph-{workload}", {})
        differences = {}
        same_output = {}
        different_output = []
        for seed in sorted(eager.keys() & graph.keys()):
            eager_gain, eager_record = eager[seed]
            graph_gain, graph_record = graph[seed]
            if eager_record["input_hash"] != graph_record["input_hash"]:
                raise ValueError(f"Modes did not receive matching input: {workload}/{seed}")
            if "model_id" in eager_record and any(
                eager_record[field] != graph_record.get(field)
                for field in ("model_id", "model_revision", "rms_epsilon", "text_chars", *SHARED_TEXT_FIELDS)
            ):
                raise ValueError(f"Modes did not receive matching registered text: {workload}/{seed}")
            differences[seed] = graph_gain - eager_gain
            if eager_record["output_hash"] == graph_record["output_hash"]:
                same_output[seed] = differences[seed]
            else:
                different_output.append(seed)
        mode_comparisons[workload] = {
            "graph_minus_eager_pp": differences,
            "descriptive_summary": summary(list(differences.values())),
            "same_output_subset": same_output,
            "different_output_seeds": different_output,
        }
    gpu = {"samples_inside_timed_generations": len(observations)}
    if observations:
        memory, utilization, power = zip(*observations)
        gpu.update(peak_vram_mib=max(memory), median_gpu_utilization_pct=statistics.median(utilization),
                   peak_board_power_w=max(power))
    report = {
        "receipts": dict(counts),
        "audited_work": {key: work[key] for key in ("eager_arms", "graph_arms", "timed_generations", "generated_tokens")},
        "case_gain_pct": {case: summary([gain for gain, _ in units.values()]) for case, units in cases.items()},
        "mode_comparisons": mode_comparisons,
        "gpu_sampled_during_timing": gpu,
    }
    if transfer_inputs:
        transfer = {}
        for (workload, seed), (_, models) in sorted(transfer_inputs.items()):
            entry = transfer.setdefault(workload, {"measured_model_modes_by_seed": {}, "shared_text_seeds": [],
                                                   "both_modes_for_both_models_seeds": []})
            entry["measured_model_modes_by_seed"][seed] = {model: sorted(lanes) for model, lanes in models.items()}
            if set(models) == TRANSFER_MODELS.keys():
                entry["shared_text_seeds"].append(seed)
                if all(lanes == {"eager", "graph"} for lanes in models.values()):
                    entry["both_modes_for_both_models_seeds"].append(seed)
        report["cross_model_shared_text"] = transfer
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.run_root), indent=2, sort_keys=True))
