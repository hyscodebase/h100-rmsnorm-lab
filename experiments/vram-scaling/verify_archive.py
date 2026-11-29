"""Verify an extracted H100 capacity extension ZIP using the Python standard library."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def upstream(result):
    fp = result["numerical"]["source_fingerprints"]
    return (fp["stream_input_sha256"], fp["weight_sha256"], fp["projection_weight_sha256"][0])


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load(p):
    return json.loads(p.read_bytes())


def table(name):
    with (R / name).open(newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    return math.isclose(float(x), float(y), rel_tol=2e-12, abs_tol=1e-10)


def main(allow_interim=False):
    inventory = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(name not in inventory and not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        inventory[name] = digest
        check(sha((ROOT / name).read_bytes()) == digest, name)
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    check(actual == set(inventory) | {"SHA256SUMS"}, "unlisted or missing files")
    pin = load(R / "source-pin.json")
    for n, h in (pin["manifest"] | pin["controller"]).items():
        check(sha((ROOT / "pinned" / n).read_bytes()) == h, n)
    design = load(R / "summary.json")
    start, end = map(datetime.fromisoformat, (design["registered_start_utc"], design["registered_end_utc"]))
    allowed = {"closed", "collecting"} if allow_interim else {"closed"}
    check(
        (end - start).total_seconds() == 7200 and design["state"] in allowed,
        "registered two-hour window and closure status",
    )
    prior_bytes = (ROOT / "prior-session.zip").read_bytes()
    check(
        sha(prior_bytes) == "7e49373e1608ec70eda015c1931ae62aebe8a23c8af27147a0c4fb28658e4c4f",
        "prior archive",
    )
    prior = ZipFile(io.BytesIO(prior_bytes))
    old_prefix = "results/projection-paired/raw/records/"
    old_pin = json.loads(prior.read("results/projection-paired/source-pin.json"))
    anchor_4210 = json.loads(prior.read(old_prefix + "paired-w8192-s4210.json"))["result"]
    old_contrasts = {}
    old_seed = {}

    def gain(rec):
        rates = rec["result"]["timing"]["median_rows_per_second"]
        fused = "triton_8warps_out_of_place"
        split = "triton_two_kernel_add_8192"
        check(set(rates) == {fused, split}, "registered comparison backends")
        return 100 * (rates[fused] / rates[split] - 1)

    for seed in range(4201, 4210):

        def get(w):
            return json.loads(prior.read(old_prefix + f"paired-w{w}-s{seed}.json"))

        old_contrasts[seed] = gain(get(4096)) - gain(get(12288))
    for width in (6144, 8192, 11008):
        old_seed[width] = gain(json.loads(prior.read(old_prefix + f"paired-w{width}-s4210.json")))
    check(close(median(old_contrasts.values()), design["old_primary_pp"]), "historical estimate")
    unit_rows = {row["key"]: row for row in table("units.csv")}
    phases = {(row["key"], int(row["round"]), int(row["position"])): row for row in table("periods.csv")}
    orders = {(row["key"], int(row["round"])): row for row in table("orders.csv")}
    sensor_rows = {(row["key"], int(row["slot"])): row for row in table("device-samples.csv")}
    paths = list((R / "raw/records").glob("*.json")) + list((R / "continuation/raw/records").glob("*.json"))
    check({p.stem for p in paths} == set(unit_rows), "closed unit inventory")
    complete_cells = defaultdict(dict)
    fingerprints = {}
    phase_count = sensor_count = in_period_count = 0
    cuda_seconds = wall_seconds = 0.0
    sample_values = defaultdict(list)
    calibrations = defaultdict(dict)
    intervals = []
    for p in paths:
        raw = p.read_bytes()
        rec = json.loads(raw)
        row = unit_rows[p.stem]
        check(row["sha256"] == sha(raw) and rec["key"] == row["key"], p.stem + " record")
        before, after = map(datetime.fromisoformat, (rec["started_utc"], rec["finished_utc"]))
        check(start <= before <= after <= end, p.stem + " timestamps")
        intervals.append((before, after))
        wall_seconds += (after - before).total_seconds()
        continuation = row["kind"] == "continuation"
        token = rec["producing_attempt_id" if continuation else "attempt"]
        attempts = [load(f) for f in (p.parents[1] / "attempts").glob(p.stem + "-*.json")]
        check(
            any(
                token == a.get("attempt_id" if continuation else "attempt") and not a["cache_only"]
                for a in attempts
            ),
            p.stem + " producer",
        )
        if continuation:
            receipts = [
                a
                for a in attempts
                if a.get("outcome") in ("saved", "recovered")
                and a.get("raw_sha256") == sha(raw)
                and a.get("producing_attempt_id") == token
            ]
        else:
            receipts = [
                a
                for a in attempts
                if a.get("status") == "closed"
                and a.get("record_sha256") == sha(raw)
                and a.get("producing_attempt") == token
            ]
        check(len(receipts) == 1, p.stem + " receipt")
        if rec["status"] != "measured":
            check(
                rec["exit_code"] != 0 and rec["status"] in ("timeout", "oom", "error"), p.stem + " failure"
            )
            continue
        v = rec["result"]
        w, rows, seed = map(int, (row["width"], row["rows"], row["seed"]))
        check(v["rows"] == rows and v["seed"] == seed and v["gate_passed"], p.stem + " numerical gate")
        if continuation:
            qualification = json.loads(prior.read(old_prefix + f"qualify-w{w}-s4200.json"))["result"]
            check(
                v["code_revision"] == pin["continuation_benchmark"] == old_pin["campaign_revision"]
                and v["source_sha256"] == old_pin["source_sha256"]
                and upstream(v) == upstream(anchor_4210),
                p.stem + " historical source and upstream inputs",
            )
        else:
            qualification = None if seed == 6100 else load(p.parent / f"r{rows}-w{w}-s6100.json")["result"]
            check(
                v["code_revision"] == pin["revision"] and v["source_sha256"] == pin["manifest"],
                p.stem + " pin",
            )
            check(rec["source_manifest_sha256"] == json_sha(pin["manifest"]), p.stem + " manifest digest")
            common = upstream(v)
            check(fingerprints.setdefault((rows, seed), common) == common, p.stem + " upstream inputs")
        check(
            rec["qualification_sha256"] == (json_sha(qualification) if qualification is not None else None),
            p.stem + " qualification digest",
        )
        for info in v["numerical"]["graph_checks"].values():
            check(info["finite_outputs"] and len(info["streams"]) == 8, p.stem + " finite")
            for stream in info["streams"]:
                fields = [s for k, s in stream.items() if "by_pair" in k]
                check(
                    len(fields) == 4 and all(len(f) == 32 and not any(f) for f in fields),
                    p.stem + " exact outputs",
                )
        t = v["timing"]
        if t:
            check(
                t["inputs_unchanged_after_timing"] and t["outputs_match_after_timing"],
                p.stem + " post timing",
            )
            rates = defaultdict(list)
            round_rates = defaultdict(dict)
            check(
                len(t["blocks"]) == 4 and t["order"][1] == list(reversed(t["order"][0])),
                p.stem + " backend orders",
            )
            for b in t["blocks"]:
                rowp = phases[p.stem, b["round"], b["position"]]
                graphs = len(b["bursts"]) * 8 * 32
                nrows = graphs * 32 * rows
                cuda = sum(burst["cuda_ms"] for burst in b["bursts"]) / 1000
                elapsed = b["end_s"] - b["start_s"]
                check(
                    elapsed >= (48 if continuation else 24)
                    and b["completed_graphs"] == graphs
                    and nrows == b["normalized_rows"]
                    and close(cuda, b["cuda_ms"] / 1000)
                    and close(cuda, rowp["cuda_seconds"])
                    and close(elapsed, rowp["wall_seconds"])
                    and close(nrows / elapsed, rowp["rows_s"])
                    and b["backend"] == rowp["backend"],
                    p.stem + " block",
                )
                rates[b["backend"]].append(nrows / elapsed)
                round_rates[b["round"]][b["backend"]] = nrows / elapsed
                for st in b["post_graph_checks"]:
                    fields = [s for k, s in st.items() if "by_pair" in k]
                    check(
                        len(fields) == 4 and all(len(f) == 32 and not any(f) for f in fields),
                        p.stem + " post outputs",
                    )
                phase_count += 1
                cuda_seconds += cuda
            check(
                all(
                    len(vals) == 2 and close(median(vals), t["median_rows_per_second"][k])
                    for k, vals in rates.items()
                ),
                p.stem + " rates",
            )
            g = gain(rec)
            for field, backend in (
                ("fused_rows_s", "triton_8warps_out_of_place"),
                ("split_rows_s", "triton_two_kernel_add_8192"),
            ):
                check(close(median(rates[backend]), row[field]), p.stem + " absolute rows/s")
            for turn, rr in round_rates.items():
                order = orders[p.stem, turn]
                calculated = 100 * (rr["triton_8warps_out_of_place"] / rr["triton_two_kernel_add_8192"] - 1)
                check(
                    close(calculated, order["round_gain_pct"]) and order["first"] == t["order"][turn][0],
                    p.stem + " order gain",
                )
            check(close(g, row["gain_pct"]), p.stem + " gain")
            if continuation:
                check(w not in old_seed, p.stem + " overlap")
                old_seed[w] = g
            else:
                complete_cells[seed][rows, w] = g
            slots = t["telemetry"]["slots"]
        else:
            slots = v["qualification_nvml"]["slots"]
            mem = [
                s["values"]
                for s in slots
                if s["status"] == "sampled" and s["values"]["vram_used_mib"] is not None
            ]
            cap = {x["vram_total_mib"] for x in mem}
            check(len(cap) == 1, p.stem + " total memory")
            top = max(x["vram_used_mib"] for x in mem)
            cap = cap.pop()
            check(
                close(top / 1024, row["qualification_peak_gib"])
                and close(100 * top / cap, row["qualification_peak_pct"]),
                p.stem + " calibration peak",
            )
            calibrations[w][rows] = (top, cap)
        for s in slots:
            if s["status"] != "sampled":
                continue
            sr = sensor_rows[p.stem, s["slot"]]
            inside = bool(t) and s.get("block") is not None
            in_period_count += int(inside)
            check(sr["utc"] == s["utc"] and sr["in_period"] == str(inside), p.stem + " sample")
            if t:
                block = next(
                    (
                        b["id"]
                        for b in t["blocks"]
                        if b["start_s"] <= s["query_start_s"] <= s["query_end_s"] <= b["end_s"]
                    ),
                    None,
                )
                check(block == s.get("block"), p.stem + " sample window")
            for key, val in s["values"].items():
                check(sr[key] == "" if val is None else close(val, sr[key]), p.stem + " sensor field")
                if inside and val is not None:
                    sample_values[key].append(val)
            sensor_count += 1
    check(
        len(phases) == phase_count and len(orders) * 2 == phase_count and len(sensor_rows) == sensor_count,
        "derived table coverage",
    )
    intervals.sort()
    check(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "overlapping processes")
    usage = design["resources"]
    check(
        close(cuda_seconds / 60, usage["cuda_min"])
        and close(wall_seconds / 60, usage["benchmark_wall_min"])
        and in_period_count == usage["in_period_samples"]
        and close(median(sample_values["gpu_busy_pct"]), usage["median_gpu_busy_pct"])
        and close(max(sample_values["vram_used_mib"]), usage["peak_vram_mib"])
        and close(median(sample_values["power_w"]), usage["median_power_w"]),
        "resource totals",
    )
    check(len(old_seed) == 6, "tenth matched seed completion")
    old_contrasts[4210] = old_seed[4096] - old_seed[12288]
    check(
        close(median(old_contrasts.values()), design["updated_primary_pp"])
        and sum(v > 0 for v in old_contrasts.values()) == design["updated_positive"],
        "updated estimate",
    )
    high = {int(k): v for k, v in load(R / "high-shapes.json").items()}
    for w, rows in high.items():
        check(
            rows in calibrations[w] and 512 in calibrations[w] and 1536 in calibrations[w],
            "qualified shapes",
        )
        pts = calibrations[w]

        def project(r0, r1):
            used0, _ = pts[r0]
            used1, cap = pts[r1]
            return max(
                1664,
                min(6144, 128 * math.floor((r1 + (0.9 * cap - used1) * (r1 - r0) / (used1 - used0)) / 128)),
            )

        candidate = project(512, 1536)
        while candidate not in pts:
            failed = load(R / "raw/records" / f"r{candidate}-w{w}-s6100.json")
            check(failed["status"] == "oom", "documented capacity backoff")
            candidate -= 256
        expected = candidate
        top, total = pts[candidate]
        if not 0.85 <= top / total <= 0.93:
            correction = min(candidate + 256, project(1536, candidate))
            if correction in pts and abs(pts[correction][0] / total - 0.9) < abs(top / total - 0.9):
                expected = correction
        check(rows == expected, "memory-only high-shape selection")
    grid = {(n, w) for w, h in high.items() for n in (512, 1536, h)}
    first = [
        (high[12288], 12288),
        (512, 4096),
        (1536, 12288),
        (high[4096], 4096),
        (512, 12288),
        (1536, 4096),
    ]
    schedule = []
    for i, seed in enumerate(range(6101, 6121)):
        rotation = i % len(first)
        schedule.extend((seed, n, w) for n, w in first[rotation:] + first[:rotation])
    ordered = sorted(
        (v for v in unit_rows.values() if v["kind"] == "scaling" and v["status"] == "measured"),
        key=lambda v: v["started_utc"],
    )
    observed = [tuple(int(v[k]) for k in ("seed", "rows", "width")) for v in ordered]
    check(observed == schedule[: len(observed)], "preregistered time order")
    nxt = design["next_registered_primary"]
    if len(observed) < len(schedule):
        check(
            tuple(nxt[k] for k in ("seed", "rows", "width")) == schedule[len(observed)],
            "next registered cell",
        )
    else:
        check(nxt is None, "complete registered grid")
    complete = sorted(s for s, v in complete_cells.items() if v.keys() == grid)
    check(complete == design["complete_scaling_seeds"], "complete scaling seeds")
    expected = {
        (s, w): v[h, w] - v[512, w]
        for s, v in complete_cells.items()
        for w, h in high.items()
        if (h, w) in v and (512, w) in v
    }
    export_rows = table("contrasts.csv") if (R / "contrasts.csv").is_file() else []
    exported = {(int(c["seed"]), int(c["width"])): c for c in export_rows}
    check(
        expected.keys() == exported.keys()
        and all(close(val, exported[k]["high_minus_low_pp"]) for k, val in expected.items()),
        "matched scaling estimates",
    )
    for (seed, width), pair in exported.items():
        low = unit_rows[f"r512-w{width}-s{seed}"]
        hi = unit_rows[f"r{high[width]}-w{width}-s{seed}"]
        for field in ("split_rows_s", "fused_rows_s"):
            change = 100 * (float(hi[field]) / float(low[field]) - 1)
            check(close(change, pair[field + "_change_pct"]), "matched absolute throughput change")
    print(
        f"Verified {len(inventory)} hashes, {len(paths)} closed records, {phase_count} periods, "
        f"{sensor_count} sensor observations and {len(complete)} complete scaling seeds."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-interim", action="store_true")
    main(parser.parse_args().allow_interim)
