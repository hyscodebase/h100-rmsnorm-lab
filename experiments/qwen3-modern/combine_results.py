"""Combine audited vLLM 0.34.0 campaign windows without counting a pair twice."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from audit_results import audit, read, summary


def combine(roots):
    windows = {}
    cases = defaultdict(dict)
    work = Counter()
    for root in roots:
        report = audit(root)
        window = root.name
        if window in windows:
            raise ValueError(f"Duplicate run directory name: {window}")
        windows[window] = {
            "status": read(root / "status.json"),
            "receipts": report["receipts"],
            "gpu": report["gpu_sampled_during_timing"],
        }
        if "cross_model_shared_text" in report:
            windows[window]["cross_model_shared_text"] = report["cross_model_shared_text"]
        work.update(report["audited_work"])
        for path in root.glob("units/*/receipt.json"):
            receipt = read(path)
            if receipt["status"] != "measured":
                continue
            case, seed = receipt["case"], receipt["seed"]
            if seed in cases[case]:
                raise ValueError(f"Duplicate measured pair: {case}/{seed}")
            cases[case][seed] = {**receipt, "window": window}

    mode_comparisons = {}
    for case, eager in cases.items():
        if not case.startswith("eager-"):
            continue
        workload = case.removeprefix("eager-")
        graph = cases.get(f"graph-{workload}", {})
        per_seed = []
        for seed in sorted(eager.keys() & graph.keys()):
            a, b = eager[seed], graph[seed]
            if a["input_hash"] != b["input_hash"]:
                raise ValueError(f"Modes used different recorded inputs: {workload}/{seed}")
            per_seed.append({
                "seed": seed, "delta_pct_points": b["gain_pct"] - a["gain_pct"],
                "same_window": a["window"] == b["window"],
                "same_output": a["output_hash"] == b["output_hash"],
            })
        values = [item["delta_pct_points"] for item in per_seed if item["same_window"]]
        mode_comparisons[workload] = {
            "within_window_descriptive": {**summary(values), "positive": sum(value > 0 for value in values)},
            "different_output": sum(not item["same_output"] for item in per_seed),
            "same_output": sum(item["same_output"] for item in per_seed),
            "cross_window": [item for item in per_seed if not item["same_window"]],
            "seeds": per_seed,
        }

    result = {
        "windows": windows,
        "audited_work": dict(work),
        "case_gain_pct": {case: summary([row["gain_pct"] for row in units.values()])
                          for case, units in cases.items()},
        "mode_comparisons": mode_comparisons,
    }
    by_model = defaultdict(dict)
    for window, evidence in windows.items():
        for workload, match in evidence.get("cross_model_shared_text", {}).items():
            suffix = workload.removeprefix("decode-").replace("-c", "-chars", 1)
            eager_graph_deltas = {
                model: {value["seed"]: value["delta_pct_points"] for value in
                        mode_comparisons.get(f"{model}-dolly-{suffix}", {}).get("seeds", [])
                        if value["same_window"]}
                for model in ("mistral", "qwen3")
            }
            for seed in match["both_modes_for_both_models_seeds"]:
                deltas = {model: values[seed] for model, values in eager_graph_deltas.items()}
                by_model[workload][seed] = {"window": window, **deltas,
                                            "mistral_minus_qwen3_pp": deltas["mistral"] - deltas["qwen3"]}
    result["same_text_model_comparisons"] = {
        workload: {"by_seed": entries, "mistral_minus_qwen3_pp": summary(
            [item["mistral_minus_qwen3_pp"] for item in entries.values()])}
        for workload, entries in by_model.items()
    }
    return result, cases


def write_csv(path, cases):
    with path.open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(("window", "case", "seed", "stock_tokens_per_s", "candidate_tokens_per_s",
                      "gain_pct", "input_sha256", "output_sha256", "model_id", "shared_text_sha256"))
        for case, units in sorted(cases.items()):
            for seed, row in sorted(units.items()):
                out.writerow((row["window"], case, seed, row["rates"]["stock"], row["rates"]["candidate"],
                              row["gain_pct"], row["input_hash"], row["output_hash"],
                              row.get("model_id", "Qwen/Qwen3-8B"), row.get("text_hash", "")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_roots", type=Path, nargs="+")
    cli.add_argument("--csv", type=Path)
    args = cli.parse_args()
    report, raw_cases = combine(args.run_roots)
    if args.csv:
        write_csv(args.csv, raw_cases)
    print(json.dumps(report, indent=2, sort_keys=True))
