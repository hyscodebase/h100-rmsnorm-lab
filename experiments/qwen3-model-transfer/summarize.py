"""Recalculate the Qwen3 throughput estimates from closed JSON checkpoints."""

import argparse
import json
from pathlib import Path
import statistics

from model_transfer import CASES, REVISION, TIMING_REPEATS, TIMING_SEEDS, digest, prompts


def summarize(directory):
    rows = []
    seen = set()
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        case = data["case"]
        seed = data["seed"]
        key = (case, seed)
        if key in seen or data["model_revision"] != REVISION or case not in CASES:
            raise ValueError(f"Unexpected checkpoint identity: {path}")
        count, length, tokens = CASES[case]
        if (data["inputs_hash"] != digest(prompts(count, length, seed))
                or (data["num_prompts"], data["prompt_length"], data["output_length"]) != (count, length, tokens)):
            raise ValueError(f"Inputs differ from the registered workload: {path}")
        seen.add(key)
        row = {"case": case, "seed": seed, "status": data["status"]}
        if data["status"].startswith("qualification"):
            shadow = next(run for run in data["runs"] if run["mode"] == "shadow")
            row.update({"checked": shadow["checked_calls"], "bit_mismatches": shadow["bit_mismatches"],
                        "shapes": shadow["shape_counts"]})
        if data["status"] == "measured":
            expected = count * tokens
            if (seed not in TIMING_SEEDS or len(data["runs"]) != 4 * TIMING_REPEATS
                    or any(data["shadow"]["bit_mismatches"].values())
                    or not data["shadow"]["checked_calls"]):
                raise ValueError(f"Incomplete measured record: {path}")
            rates = {"stock": [], "candidate": []}
            for p in data["periods"]:
                runs = [run for run in data["runs"] if run["period"] == p["period"]]
                if (len(runs) != TIMING_REPEATS or {run["repeat"] for run in runs} != set(range(TIMING_REPEATS))
                    or any(
                    run["mode"] != p["mode"] or run["output_tokens"] != expected
                    or run["output_hash"] != data["shadow"]["output_hash"]
                    or run["candidate_calls"] != (data["shadow"]["checked_calls"] if p["mode"] == "candidate" else 0)
                    for run in runs
                )):
                    raise ValueError(f"Incomplete or inconsistent period: {path}")
                elapsed = sum(run["wall_s"] for run in runs)
                rates[p["mode"]].append(expected * TIMING_REPEATS / elapsed)
            stock, candidate = (statistics.median(rates[mode]) for mode in ("stock", "candidate"))
            gain = candidate / stock - 1
            if abs(data["throughput_gain"] - gain) > 1e-10:
                raise ValueError(f"Throughput calculation differs: {path}")
            row.update({"stock_tokens_per_s": stock, "candidate_tokens_per_s": candidate,
                        "gain_pct": 100 * gain, "timed_wall_s": sum(r["wall_s"] for r in data["runs"]),
                        "generated_tokens": sum(r["output_tokens"] for r in data["runs"]),
                        "eligible_calls_per_generation": data["shadow"]["checked_calls"],
                        "stock_period_change_pct": 100 * (rates["stock"][1] / rates["stock"][0] - 1)})
            for mode in rates:
                metrics = [m for run in data["runs"] if run["mode"] == mode for m in run["request_metrics"]]
                row[f"{mode}_request_metrics_count"] = len(metrics)
                if metrics:
                    row[f"{mode}_median_ttft_ms"] = 1000 * statistics.median(m["ttft_s"] for m in metrics)
                    row[f"{mode}_median_request_latency_ms"] = 1000 * statistics.median(
                        m["end_to_end_s"] for m in metrics)
        rows.append(row)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoints", type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.checkpoints), indent=2))
