"""Summarize an audited three-way report at the input-seed level.

Primary = registered seeds 9600–9611. Extension = later seeds only. All = both.
Within-mode values are percent throughput gains. Across-mode values are Graph
minus eager gain, in percentage points, for the same seed/model/input hashes.
Order strata record whether the numerator arm ran before or after its denominator
in each mode. Positive counts and order strata describe observed batches. The two-sided,
equal-tailed median intervals assume independent draws from a continuous
distribution. The binomial coverage is pointwise, with no multiplicity
adjustment. The GPU and corpus are shared across seeds. At n < 6 the 95%
interval has no finite distribution-free two-sided endpoints, so cells are blank.

With --state, verify the registration and worker-file SHA-256 fingerprints and
recompute gains from the first four, last four or seven fastest generations in
each arm. --repeat-csv performs the same reconstruction from the SHA-256-bound
portable repetition export produced by export_three_way.py. The registered primary estimate always uses all eight. Dropping each
arm's slowest observation is a post-hoc influence diagnostic.

Usage: python3 analyze_three_way.py AUDIT.json --output-dir RESULTS [--state STATE]
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import median
import tempfile

ARMS = {"native", "stock", "candidate"}
CONTRASTS = (("stock", "native"), ("candidate", "stock"), ("candidate", "native"))
MODELS = {"qwen3": "Qwen/Qwen3-8B", "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
PRIMARY = range(9600, 9612)
INPUT_KEYS = ("input_hash", "text_hash", "dolly_row_indices_sha256")


def median_interval(values):
    """Innermost symmetric order-statistic interval with >=95% binomial coverage."""
    n = len(values)
    if n < 6:
        return "", "", "", ""
    ordered = sorted(values)
    rank = 0
    tail = 0
    total = 2 ** n
    for k in range(1, n // 2 + 1):
        next_tail = tail + math.comb(n, k - 1)
        if 40 * next_tail > total:
            break
        rank, tail = k, next_tail
    return ordered[rank - 1], ordered[-rank], rank, 1 - 2 * tail / total


def index_report(report):
    measured = defaultdict(dict)
    for row in report["measured_units"]:
        key, seed = (row["model"], row["mode"]), row["seed"]
        if seed in measured[key] or len(row["order"]) != 3 or set(row["order"]) != ARMS:
            raise ValueError(f"Duplicate input or invalid arm order for {key}, seed {seed}")
        for a, b in CONTRASTS:
            recorded = row["gains_pct"][f"{a}_vs_{b}"]
            ratio = 100 * (row["rates_tok_per_s"][a] / row["rates_tok_per_s"][b] - 1)
            if not math.isfinite(ratio) or not math.isclose(recorded, ratio, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"Inconsistent contrast for {key}, seed {seed}")
        measured[key][seed] = row

    registered = {}
    for case, cell in report["all_complete"]["cases"].items():
        mode, model, *_ = case.split("-")
        key = MODELS[model], mode
        seen, missing = set(cell["seeds"]), set(cell["missing_seeds"])
        if (key in registered or mode not in ("eager", "graph") or seen != set(measured[key])
                or seen & missing or len(seen | missing) != cell["registered"]):
            raise ValueError(f"Audited seed list and measured unit rows disagree for {case}")
        registered[key] = seen | missing
    total = sum(map(len, measured.values()))
    if (sum(map(len, registered.values())) != report["registered_units"]
            or total != report["counts"].get("measured", 0) or set(measured) - registered.keys()
            or any(seed < PRIMARY.start for seeds in registered.values() for seed in seeds)):
        raise ValueError("Registration and measured unit inventory disagree")
    return registered, measured


def order_label(row, a, b):
    return "num_first" if row["order"].index(a) < row["order"].index(b) else "den_first"


def measurements(model, mode, registered, measured, a, b):
    contrast = f"{a}_vs_{b}"
    if mode != "graph_minus_eager":
        cell = (model, mode)
        return registered[cell], {
            seed: (r["gains_pct"][contrast], order_label(r, a, b))
            for seed, r in measured[cell].items()
        }
    eager, graph = measured[model, "eager"], measured[model, "graph"]
    deltas = {}
    for seed in eager.keys() & graph.keys():
        e, g = eager[seed], graph[seed]
        if any(e[k] != g[k] for k in INPUT_KEYS):
            continue
        order = f"eager_{order_label(e, a, b)}__graph_{order_label(g, a, b)}"
        deltas[seed] = g["gains_pct"][contrast] - e["gains_pct"][contrast], order
    return registered[model, "eager"] & registered[model, "graph"], deltas


def describe(xs):
    return {"n": len(xs), "positive": sum(x > 0 for x in xs), "zero": xs.count(0),
            "negative": sum(x < 0 for x in xs), "median": median(xs) if xs else ""}


def cohort_seeds(planned):
    return (("primary_9600_9611", planned.intersection(PRIMARY)),
            ("extension_9612_onward", planned.difference(PRIMARY)), ("all_registered", planned))


def unit_name(mode):
    return "percentage_points" if mode == "graph_minus_eager" else "percent"


def panels(registered, measured):
    models = sorted({key[0] for key in registered})
    modes = ("eager", "graph", "graph_minus_eager")
    for model, mode, (a, b) in product(models, modes, CONTRASTS):
        planned, obs = measurements(model, mode, registered, measured, a, b)
        for cohort, seeds in cohort_seeds(planned):
            info = {"cohort": cohort, "model": model, "mode": mode, "contrast": f"{a}_vs_{b}",
                    "unit": unit_name(mode)}
            yield info, len(seeds), {seed: obs[seed] for seed in sorted(seeds & obs.keys())}


def tables(report):
    registered, measured = index_report(report)
    summaries, orders = [], []
    for info, registered_n, obs in panels(registered, measured):
        values = [v for v, order in obs.values()]
        lo, hi, rank, coverage = median_interval(values)
        summaries.append({**info, "registered_n": registered_n, **describe(values),
                          "median_ci_low": lo, "median_ci_high": hi,
                          "lower_order_rank": rank, "binomial_coverage": coverage})
        strata = defaultdict(list)
        for value, order in obs.values():
            strata[order].append(value)
        for order, xs in sorted(strata.items()):
            orders.append({**info, "arm_order_stratum": order, **describe(xs)})
    return summaries, orders


def rates_from_repeats(raw, audit_row, arm):
    period, = raw["periods"]
    runs = period["runs"]
    lengths = [48] * 512
    if (len(runs) != 8 or raw["seed"] != audit_row["seed"] or raw["spec"]["name"] != audit_row["case"]
            or raw["arm"] != arm or period["arm"] != arm or raw["input_hash"] != audit_row["input_hash"]
            or any(r["arm"] != arm or r["output_lengths"] != lengths
                   or r["output_hash"] != audit_row["output_hash"]
                   or not math.isfinite(r["wall_s"]) or r["wall_s"] <= 0 for r in runs)):
        raise ValueError("Raw arm differs from the audited eight full-generation repeats")
    times = [r["wall_s"] for r in runs]
    return repeat_rates(times, sum(lengths))


def repeat_rates(times, tokens_per_run):
    if len(times) != 8 or tokens_per_run != 512 * 48 or any(not math.isfinite(x) or x <= 0 for x in times):
        raise ValueError("Expected eight positive finite repeat durations for a 512 × 48-token batch")
    subsets = {"all_8": times, "first_4": times[:4], "last_4": times[4:],
               "omit_slowest_1": sorted(times)[:-1]}
    return {rule: len(xs) * tokens_per_run / sum(xs) for rule, xs in subsets.items()}


def repeat_table(report, state):
    if hashlib.sha256((state / "registration.json").read_bytes()).hexdigest() != report["registration_sha256"]:
        raise ValueError("Raw state registration does not match the audit")
    def load_rates(row):
        unit = state / "units" / f"{row['case']}-s{row['seed']}"
        rates = {}
        for index, arm in enumerate(row["order"]):
            content = (unit / f"{index:02d}-{arm}.json").read_bytes()
            if hashlib.sha256(content).hexdigest() != row["arms"][arm]["result_sha256"]:
                raise ValueError(f"Raw arm checksum mismatch in {unit} for {arm}")
            rates[arm] = rates_from_repeats(json.loads(content), row, arm)
        return rates
    return summarize_repeats(report, load_rates)


def repeat_csv_table(report, path):
    expected_hash = report["evidence"]["repeats_sha256"]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_hash:
            raise ValueError("Repeat CSV checksum differs from the compact audit")
    repeats = defaultdict(dict)
    with path.open(newline="") as handle:
        for item in csv.DictReader(handle):
            key = (item["case"], int(item["seed"]), item["arm"])
            index = int(item["repeat"])
            if index in repeats[key]:
                raise ValueError(f"Duplicate repeat for {key}")
            repeats[key][index] = item

    def load_rates(row):
        rates = {}
        for arm in ARMS:
            key = (row["case"], row["seed"], arm)
            values = repeats.pop(key, {})
            if set(values) != set(range(8)):
                raise ValueError(f"Missing or extra repeats for {key}")
            runs = [values[i] for i in range(8)]
            if any(int(r["output_tokens"]) != 512 * 48 or
                   r["result_sha256"] != row["arms"][arm]["result_sha256"] for r in runs):
                raise ValueError(f"Repeat identity differs for {key}")
            rates[arm] = repeat_rates([float(r["wall_s"]) for r in runs], int(runs[0]["output_tokens"]))
        return rates

    output = summarize_repeats(report, load_rates)
    if repeats:
        raise ValueError("Repeat CSV contains unregistered arms")
    return output


def summarize_repeats(report, load_rates):
    by_rule = {rule: [] for rule in ("all_8", "first_4", "last_4", "omit_slowest_1")}
    for row in report["measured_units"]:
        rates = load_rates(row)
        for arm in ARMS:
            if not math.isclose(rates[arm]["all_8"], row["rates_tok_per_s"][arm], rel_tol=1e-10):
                raise ValueError(f"All-repeat reconstruction failed for {row['case']}, seed {row['seed']}, arm {arm}")
        for rule in by_rule:
            selected = {arm: vals[rule] for arm, vals in rates.items()}
            gains = {f"{a}_vs_{b}": 100 * (selected[a] / selected[b] - 1) for a, b in CONTRASTS}
            by_rule[rule].append({**row, "rates_tok_per_s": selected, "gains_pct": gains})

    output = []
    registered, baseline = index_report(report)
    for rule, rows in by_rule.items():
        _, measured = index_report({**report, "measured_units": rows})
        fitted = panels(registered, measured)
        primary = panels(registered, baseline)
        for (info, registered_n, obs), (base_info, _, base) in zip(fitted, primary, strict=True):
            if info != base_info or obs.keys() != base.keys():
                raise ValueError("Repeat subsets lost an input or context")
            values = [value for value, order in obs.values()]
            shifts = {s: obs[s][0] - base[s][0] for s in obs}
            largest_seed, largest_shift, median_shift = "", "", ""
            if shifts:
                median_shift = median(values) - median(value for value, order in base.values())
                largest_seed = max(shifts, key=lambda s: abs(shifts[s]))
                largest_shift = shifts[largest_seed]
                if abs(largest_shift) <= 1e-10:
                    largest_seed, largest_shift = "", 0
            output.append({"repeat_rule": rule, **info, "registered_n": registered_n, **describe(values),
                           "median_shift_from_all_8_pp": median_shift, "largest_seed_shift_pp": largest_shift,
                           "largest_shift_seed": largest_seed})
    return output


def save(path, rows, fields):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", newline="", delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()})
    Path(tmp.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    repeats_input = parser.add_mutually_exclusive_group()
    repeats_input.add_argument("--repeat-csv", type=Path, help="Portable repeat export bound to compact audit")
    repeats_input.add_argument("--state", type=Path, help="Raw state directory for optional repeat sensitivity")
    args = parser.parse_args()
    report = json.loads(args.audit.read_text())
    summaries, orders = tables(report)
    repeats = (repeat_csv_table(report, args.repeat_csv) if args.repeat_csv else
               repeat_table(report, args.state) if args.state else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save(args.output_dir / "median_contrasts.csv", summaries, list(summaries[0]))
    save(args.output_dir / "order_sensitivity.csv", orders,
         ["cohort", "model", "mode", "contrast", "unit", "arm_order_stratum", "n",
          "positive", "zero", "negative", "median"])
    if repeats is not None:
        save(args.output_dir / "repeat_sensitivity.csv", repeats, list(repeats[0]))


if __name__ == "__main__":
    main()
