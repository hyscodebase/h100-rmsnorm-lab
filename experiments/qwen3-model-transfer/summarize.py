"""Recalculate the Qwen3 throughput estimates from closed JSON checkpoints."""

import argparse
import json
from pathlib import Path
import statistics

from model_transfer import CASES, REVISION, TIMING_REPEATS, TIMING_SEEDS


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
        seen.add(key)
        row = {"case": case, "seed": seed, "status": data["status"]}
        if data["status"].startswith("qualification"):
            shadow = next(run for run in data["runs"] if run["mode"] == "shadow")
            row.update({"checked": shadow["checked_calls"], "bit_mismatches": shadow["bit_mismatches"],
                        "shapes": shadow["shape_counts"]})
        if data["status"] == "measured":
            expected = CASES[case][0] * CASES[case][2]
            if (seed not in TIMING_SEEDS or len(data["runs"]) != 4 * TIMING_REPEATS
                    or any(data["shadow"]["bit_mismatches"].values())
                    or not data["shadow"]["checked_calls"]):
                raise ValueError(f"Incomplete measured record: {path}")
            rates = {"stock": [], "candidate": []}
            for p in data["periods"]:
                runs = [run for run in data["runs"] if run["period"] == p["period"]]
                if len(runs) != TIMING_REPEATS or any(
                    run["mode"] != p["mode"] or run["output_tokens"] != expected
                    or run["output_hash"] != data["shadow"]["output_hash"] for run in runs
                ):
                    raise ValueError(f"Incomplete or inconsistent period: {path}")
                elapsed = sum(run["wall_s"] for run in runs)
                rates[p["mode"]].append(expected * TIMING_REPEATS / elapsed)
            stock, candidate = (statistics.median(rates[mode]) for mode in ("stock", "candidate"))
            gain = candidate / stock - 1
            if abs(data["throughput_gain"] - gain) > 1e-10:
                raise ValueError(f"Throughput calculation differs: {path}")
            row.update({"stock_tokens_per_s": stock, "candidate_tokens_per_s": candidate,
                        "gain_pct": 100 * gain})
        rows.append(row)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoints", type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.checkpoints), indent=2))
