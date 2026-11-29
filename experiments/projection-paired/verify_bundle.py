"""Verify an extracted H100 data archive and recalculate its comparisons with standard Python."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import median


FUSED = "triton_8warps_out_of_place"
SPLIT = "triton_two_kernel_add_8192"


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(observed, published):
    return math.isclose(float(observed), float(published), rel_tol=1e-10, abs_tol=1e-9)


def checked_file(root, path):
    resolved = path.resolve()
    require(resolved.is_relative_to(root), f"Archive member outside its root: {path.name}")
    return resolved


def rates(raw, minimum_seconds):
    blocks = raw["timing"]["blocks"]
    require(len(blocks) == 4 and raw["gate_passed"], "Incomplete numerical or timing record")
    orders = []
    for group in (0, 1):
        pair = sorted((b for b in blocks if b["round"] == group), key=lambda b:b["position"])
        order = tuple(b["backend"] for b in pair)
        require(len(order) == 2 and set(order) == {FUSED, SPLIT}, "Missing matched execution order")
        orders.append(order)
    require(orders[0] == orders[1][::-1], "The two backend orders do not cross over")
    require(all(b["wall_seconds"] >= minimum_seconds for b in blocks), "Measurement below its registered duration")
    fused, split = [median(b["normalized_rows"]/b["wall_seconds"] for b in blocks if b["backend"] == name)
                    for name in (FUSED, SPLIT)]
    return fused, split, 100*(fused/split-1)


def check_archive(root):
    root = root.resolve()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = checked_file(root, root/name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch: {name}")
    data = root/"results/projection-paired"
    summary = json.loads((data/"summary.json").read_bytes())
    plan = json.loads((root/"experiments/projection-paired/plan.json").read_bytes())
    old_paths = {r["case"]:r["raw_file"] for r in read_csv(data/"periods.csv") if r["collection"] == "archived_original"}
    gains, original_pairs = {}, 0
    for row in read_csv(data/"comparisons.csv"):
        key = row["key"]
        raw = json.loads(checked_file(root,data/row["new_record"]).read_bytes())["result"]
        historical = row["kind"] == "historical"
        seconds = plan["historical_period_seconds"] if historical else plan["paired_period_seconds"]
        fused,split,gain = rates(raw,seconds)
        require(all(equal(v,row[k]) for v,k in ((fused,"fused_rows_per_second"),(split,"split_rows_per_second"),(gain,"gain_percent"))), key)
        if historical:
            original = json.loads(checked_file(root,data/old_paths[key]).read_bytes())
            a,b,old_gain = rates(original,seconds)
            require(all(equal(v,row[k]) for v,k in ((a,"original_fused_rows_per_second"),(b,"original_split_rows_per_second"),
                                                    (old_gain,"original_gain_percent"),(gain-old_gain,"gain_change_pp"))), key)
            require(raw["numerical"]["source_fingerprints"] == original["numerical"]["source_fingerprints"], key)
            original_pairs += 1
        else:
            gains.setdefault(int(row["seed"]),{})[int(row["width"])] = gain
    require(original_pairs == 9, "Missing historical controls")
    contrasts = {str(seed):v[4096]-v[12288] for seed,v in gains.items() if set(v) == set(plan["widths"])}
    published = summary["complete_seed_contrasts_pp"]
    require(contrasts.keys() == published.keys() and all(equal(v,published[k]) for k,v in contrasts.items()), "Primary contrasts differ")
    if contrasts:
        require(equal(median(contrasts.values()),summary["median_contrast_pp"]), "Primary median differs")
    direction = all(v>0 for v in contrasts.values()) if len(contrasts)>=plan["minimum_common_seeds"] else None
    require(direction == summary["direction_consistent"], "Directional decision differs")
    tail_table = data/"bookend/comparisons.csv"
    late_count = 0
    if tail_table.exists():
        cutoff = datetime.fromisoformat(plan["window_end_utc"]).timestamp()
        for row in read_csv(tail_table):
            name = f'historical-w{row["width"]}-s{row["seed"]}.json'
            early = json.loads((data/"raw/records"/name).read_bytes())
            late = json.loads((data/"bookend/records"/name).read_bytes())
            require(early["campaign_revision"] != late["campaign_revision"] and early["source_revision"] == late["source_revision"], name)
            start, end = (datetime.fromisoformat(late[k]).timestamp() for k in ("started_utc","finished_utc"))
            require(cutoff-315 <= start < end <= cutoff, name)
            require(early["result"]["numerical"]["source_fingerprints"] == late["result"]["numerical"]["source_fingerprints"], name)
            a, b, early_gain = rates(early["result"],plan["historical_period_seconds"])
            c, d, late_gain = rates(late["result"],plan["historical_period_seconds"])
            require(all(equal(v,row[k]) for v,k in ((a,"early_fused_rows_s"),(b,"early_split_rows_s"),
                         (c,"late_fused_rows_s"),(d,"late_split_rows_s"),(early_gain,"early_gain_percent"),
                         (late_gain,"late_gain_percent"),(late_gain-early_gain,"gain_change_pp"))), name)
            late_count += 1
    width_rows = read_csv(root/"tables/width-comparisons.csv")
    require(len(width_rows) == 24, "Missing width comparisons")
    for row in width_rows:
        raw = json.loads(checked_file(root,root/row["raw_path"]).read_bytes())
        phase_rates = {p["backend"]:p["logical_input_plus_output_GB_per_s"] for p in raw["sustained_phases"]}
        best = max(phase_rates["triton_4w_1r"],phase_rates["triton_8w_1r"])
        candidate = phase_rates["triton_4w_4r"]
        a, b = (100*(candidate/base-1) for base in (best,phase_rates["torch_compile"]))
        require(equal(a,row["gain_vs_fastest_1row_pct"]) and equal(b,row["gain_vs_compile_pct"]), row["case"])
        require((min(a,b)>=5) == (row["passes_both_5pct"]=="True"), row["case"])
    hourly, units = read_csv(data/"session-hours.csv"), read_csv(data/"session-units.csv")
    require(equal(sum(float(h["measured_cuda_s"]) for h in hourly),sum(float(u["measured_cuda_s"]) for u in units)), "CUDA time differs")
    with (root/"tables/in-period-device-samples.csv").open(newline="") as f:
        samples = sum(r["collection"] not in ("archived_original","width_prior") for r in csv.DictReader(f))
    require(samples == sum(int(h["in_period_samples"]) for h in hourly) == sum(int(u["in_period_samples"]) for u in units), "Device sample count differs")
    return {"historical_pairs":original_pairs,"late_controls":late_count,"new_width_seed_cases":sum(map(len,gains.values())),
            "complete_seeds":len(contrasts),"median_contrast_pp":median(contrasts.values()) if contrasts else None,
            "width_cases":len(width_rows),"in_session_samples":samples,"closed_session_units":len(units)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=Path.cwd(),help="Top level of the extracted archive.")
    print(json.dumps(check_archive(parser.parse_args().directory),indent=2))
