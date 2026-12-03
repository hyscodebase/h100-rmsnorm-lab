"""Summarize GPU point samples and match timestamped observations to generation."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics


def stats(rows):
    return {"samples": len(rows), "median_gpu_pct": statistics.median(r[1] for r in rows),
            "peak_gpu_pct": max(r[1] for r in rows), "peak_vram_mib": max(r[2] for r in rows),
            "median_w": statistics.median(r[3] for r in rows), "peak_w": max(r[3] for r in rows)}


def load_samples(path):
    valid = []
    rejected = 0
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            try:
                if len(row) != 11:
                    raise ValueError("incomplete device row")
                ts = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                util = float(row[5].strip().removesuffix(" %"))
                memory = float(row[4].strip().removesuffix(" MiB"))
                watts = float(row[7].strip().removesuffix(" W"))
            except ValueError:
                rejected += 1
            else:
                valid.append((ts, util, memory, watts))
    return valid, rejected


def summarize(root):
    units = []
    all_samples = []
    rejected = 0
    by_case_and_mode = defaultdict(list)
    for path in sorted((root / "telemetry").glob("*.csv")):
        d = json.loads((root / "checkpoints" / f"{path.stem}.json").read_text())
        dataset, bad = load_samples(path)
        rejected += bad
        all_samples.extend(dataset)
        if dataset:
            units.append({"case": d["case"], "seed": d["seed"], **stats(dataset)})
        if d["status"] != "measured":
            continue
        windows = []
        for run in d["runs"]:
            if "started_utc" in run:
                windows.append((datetime.fromisoformat(run["started_utc"]),
                                datetime.fromisoformat(run["finished_utc"]), run["mode"]))
        for sample in dataset:
            for start, finish, mode in windows:
                if start <= sample[0] < finish:
                    by_case_and_mode[(d["case"], mode)].append(sample)
                    break
    return {"whole_unit_point_samples": stats(all_samples) if all_samples else {},
            "rejected_csv_rows": rejected, "unit_observations": units,
            "timed_window_point_samples": [
                {"case": case, "mode": mode, **stats(rows)}
                for (case, mode), rows in sorted(by_case_and_mode.items())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.results), indent=2))
