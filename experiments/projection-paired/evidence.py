"""Check the published projection records and reconstruct paired estimates from raw periods."""

from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

import study
import projection_chain_report as previous

ROOT = study.ROOT
OUT = ROOT / "results/projection-paired"
RECORDS = OUT / "raw/records"
ATTEMPTS = OUT / "raw/attempts"
PIN = OUT / "source-pin.json"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=512)
def blob(revision, name):
    if not re.fullmatch("[a-f0-9]{40}", revision) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Invalid archived source path")
    return subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)


@lru_cache(maxsize=30)
def historical(job):
    name = study.historical_path(job).relative_to(ROOT).as_posix()
    return json.loads(blob(study.PLAN["historical_tree"], name))


@lru_cache(maxsize=8)
def fresh_manifest(revision):
    return {name: sha(blob(revision, name)) for name in study.FRESH_SOURCES}


@lru_cache(maxsize=4)
def controller_manifest(revision):
    names = ("lab.py", "gemm_plan.py", "materialized_plan.py", "residual_plan.py")
    names += tuple(
        "experiments/projection-paired/" + s + ".py"
        for s in ("collect", "evidence", "tables", "remote_driver")
    )
    names += tuple(
        "experiments/rmsnorm-residual/vllm/" + s + ".py"
        for s in (
            "copy_free_report",
            "projection_chain_report",
            "sixteen_warp_report",
            "split_schedule_report",
            "split_schedule_run",
            "sustained_report",
            "transfer_report",
        )
    )
    return {name: sha(blob(revision, name)) for name in names}


def checked_pin():
    pin = json.loads(PIN.read_bytes())
    revision = pin["campaign_revision"]
    manifest = fresh_manifest(revision)
    if pin["study_id"] != study.ID or pin["source_sha256"] != manifest:
        raise ValueError("Public pin differs from the registered study sources")
    controls = controller_manifest(revision)
    if pin["controller_sha256"] != controls:
        raise ValueError("Publication, transport and audit sources differ from the public pin")
    if any(sha((ROOT / name).read_bytes()) != digest for name, digest in (manifest | controls).items()):
        raise ValueError("Checkout benchmark bytes differ from the registered source revision")
    if pin["historical_tree"] != study.PLAN["historical_tree"]:
        raise ValueError("Historical comparison tree differs from the plan")
    return revision


def expected_source(job, revision):
    if job.is_historical:
        old = historical(job)
        return old["code_revision"], old["source_sha256"]
    return revision, fresh_manifest(revision)


def common_fingerprints(raw):
    fp = raw["numerical"]["source_fingerprints"]
    return [
        *(h for pair in fp["stream_input_sha256"] for h in pair),
        fp["weight_sha256"],
        fp["projection_weight_sha256"][0],
    ]


def verify_job(job, rec, campaign, qualified=None):
    source, manifest = expected_source(job, campaign)
    for path, expected in manifest.items():
        if sha(blob(source, path)) != expected:
            raise ValueError(f"Frozen Git bytes differ for {path}")
    if (
        rec["key"] != job.key
        or rec["campaign_revision"] != campaign
        or rec["source_revision"] != source
        or rec["manifest_sha256"] != sha(canonical(manifest))
        or rec["controller_manifest_sha256"] != sha(canonical(controller_manifest(campaign)))
        or rec["driver_sha256"]
        != controller_manifest(campaign)["experiments/projection-paired/remote_driver.py"]
        or rec["qualification_sha256"] != (sha(canonical(qualified)) if qualified is not None else None)
        or not re.fullmatch("[a-f0-9]{32}", rec["producing_attempt_id"])
    ):
        raise ValueError(f"Incorrect identity or qualification for {job.key}")
    start = datetime.fromisoformat(rec["started_utc"]).timestamp()
    end = datetime.fromisoformat(rec["finished_utc"]).timestamp()
    if not study.BEGIN - 5 <= start <= end <= study.END + 3:
        raise ValueError("Remote computation falls outside the collection window")
    if rec["exit_code"] or rec["status"] != "measured":
        raise ValueError(f"Saved remote failure for {job.key}: {rec.get('failure')}")
    raw = rec["result"]
    rs = datetime.fromisoformat(raw["started_utc"]).timestamp()
    re_ = datetime.fromisoformat(raw["finished_utc"]).timestamp()
    if not start - 0.1 <= rs <= re_ <= end + 0.1:
        raise ValueError("Benchmark clocks fall outside its fresh remote launch")
    anchor_name = study.chain.ANCHOR.relative_to(ROOT).as_posix()
    anchor = json.loads(blob(source, anchor_name))
    previous.verify_record(raw, job.seed, anchor, manifest, source, workload=study.workload(job))
    if not raw["gate_passed"] or (job.is_timing and raw["effect"] is None):
        raise ValueError(f"Four-output numerical or post-timing gate failed for {job.key}")
    if job.is_historical:
        old = historical(job)
        if (
            raw["numerical"]["source_fingerprints"] != old["numerical"]["source_fingerprints"]
            or raw["numerical"]["capture_audits"] != old["numerical"]["capture_audits"]
            or raw["gemm"] != old["gemm"]
            or raw["environment"] != old["environment"]
            or raw["asset"] != old["asset"]
            or not old["gate_passed"]
        ):
            raise ValueError("Original and repeat input, weight, binary or anchor checks differ")
        if job.is_timing and raw["timing"]["order"] != old["timing"]["order"]:
            raise ValueError("Original and repeat execution order differs")


def load_saved(campaign):
    saved = {}
    paired_inputs = {}
    seed_owner = {}
    jobs = list(study.ordered_jobs())
    valid = {j.key for j in jobs}
    if any(p.stem not in valid for p in RECORDS.glob("*.json")):
        raise ValueError("Unregistered measurement in the archive")
    gap = False
    for job in jobs:
        path = RECORDS / (job.key + ".json")
        if not path.exists():
            gap = True
            continue
        if gap:
            raise ValueError("A required earlier measurement is absent")
        data = path.read_bytes()
        rec = json.loads(data)
        receipts = [json.loads(p.read_bytes()) for p in ATTEMPTS.glob(f"{job.key}-*.json")]
        matches = [
            a
            for a in receipts
            if a.get("raw_sha256") == sha(data)
            and a.get("producing_attempt_id") == rec["producing_attempt_id"]
            and a.get("outcome") in ("saved", "recovered")
        ]
        if len(matches) != 1:
            raise ValueError(f"Exactly one closing receipt is needed for {job.key}")
        qual = saved[job.qualification]["result"] if job.is_timing else None
        verify_job(job, rec, campaign, qual)
        if not job.is_historical:
            common = common_fingerprints(rec["result"])
            if paired_inputs.setdefault(job.seed, common) != common:
                raise ValueError(f"Shared upstream tensors changed across widths for seed {job.seed}")
            if any(seed_owner.setdefault(h, job.seed) != job.seed for h in common):
                raise ValueError("Two different registered seeds share upstream input bytes")
        saved[job] = rec
    return saved


def effect(raw):
    rates = raw["timing"]["median_rows_per_second"]
    return 100 * (rates[study.chain.FUSED] / rates[study.chain.SPLIT] - 1)


def summarize(saved):
    rows, anchors = [], []
    gains_by_seed = defaultdict(dict)
    phases, sample_count, warm, measured, events, run_wall = 0, 0, 0.0, 0.0, 0.0, 0.0
    observed = defaultdict(list)
    for job, rec in saved.items():
        raw = rec["result"]
        run_wall += raw["wall_seconds"]
        if not job.is_timing:
            continue
        timing = raw["timing"]
        rates = timing["median_rows_per_second"]
        gain = effect(raw)
        row = {
            "key": job.key,
            "kind": job.kind,
            "seed": job.seed,
            "width": job.width,
            "split_rows_per_second": rates[study.chain.SPLIT],
            "fused_rows_per_second": rates[study.chain.FUSED],
            "gain_percent": gain,
        }
        if job.is_historical:
            old = historical(job)
            old_rates = old["timing"]["median_rows_per_second"]
            row.update(
                original_gain_percent=effect(old),
                gain_change_pp=gain - effect(old),
                original_fused_rows_per_second=old_rates[study.chain.FUSED],
                original_split_rows_per_second=old_rates[study.chain.SPLIT],
            )
            anchors.append(row)
        else:
            gains_by_seed[job.seed][job.width] = gain
        for block in timing["blocks"]:
            phases += 1
            warm += block["warmup"]["wall_seconds"]
            measured += block["wall_seconds"]
            events += block["cuda_ms"] / 1000
        for slot in timing["telemetry"]["slots"]:
            if slot["status"] != "sampled" or slot.get("block") is None:
                continue
            sample_count += 1
            for k, v in slot["values"].items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    observed[k].append(v)
        rows.append(row)
    contrasts = {
        seed: vals[4096] - vals[12288]
        for seed, vals in gains_by_seed.items()
        if set(vals) == set(study.WIDTHS)
    }
    width_summary = {}
    for width in study.WIDTHS:
        gains = [g[width] for g in gains_by_seed.values() if width in g]
        if gains:
            width_summary[width] = {
                "n": len(gains),
                "median_gain_percent": statistics.median(gains),
                "all_at_least_1pct": all(v >= study.PLAN["target_gain_percent"] for v in gains),
            }
    return {
        "accepted": len(saved),
        "counts": dict(Counter(j.kind for j in saved)),
        "rows": rows,
        "width_summary": width_summary,
        "complete_seed_contrasts_pp": contrasts,
        "median_contrast_pp": statistics.median(contrasts.values()) if contrasts else None,
        "direction_consistent": all(x > 0 for x in contrasts.values())
        if len(contrasts) >= study.PLAN["minimum_common_seeds"]
        else None,
        "historical_timing_pairs": len(anchors),
        "resources": {
            "benchmark_wall_seconds": run_wall,
            "max_pytorch_allocated_bytes": max(
                (r["result"]["pytorch_peak_allocated_bytes"] for r in saved.values()), default=0
            ),
            "max_pytorch_reserved_bytes": max(
                (r["result"]["pytorch_peak_reserved_bytes"] for r in saved.values()), default=0
            ),
            "measured_windows": phases,
            "measured_wall_seconds": measured,
            "coordinated_cuda_seconds": events,
            "warmup_wall_seconds": warm,
            "in_window_nvml_samples": sample_count,
            "diagnostic_sample_metrics": {
                k: {"n": len(v), "median": statistics.median(v), "max": max(v)} for k, v in observed.items()
            },
        },
    }
