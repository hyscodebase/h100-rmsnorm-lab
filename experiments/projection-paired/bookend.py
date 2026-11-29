"""Use the residual session budget for preregistered early/late timing controls."""

import argparse
from datetime import datetime
import json
import re
import time
import uuid

import collect
import evidence
import study
from tables import csv_bytes


OUT = evidence.OUT / "bookend"
RECORDS, ATTEMPTS = OUT / "records", OUT / "attempts"
PIN = OUT / "source-pin.json"
FIRST = study.END - 315
CASES = ((4096, 178), (12288, 182), (6144, 186))
FILES = ("experiments/projection-paired/bookend.py", "experiments/projection-paired/BOOKEND.md")


class ShortControl(study.Job):
    @property
    def limit(self):
        return 110


def checked_revision(primary):
    pin = json.loads(PIN.read_bytes())
    revision = pin["revision"]
    if revision == primary or pin["primary_revision"] != primary:
        raise ValueError("The two cohorts require their registered, distinct revisions.")
    expected = {name: evidence.sha(evidence.blob(revision, name)) for name in FILES}
    if expected != pin["files"] or any(evidence.sha((study.ROOT / f).read_bytes()) != d for f, d in expected.items()):
        raise ValueError("The late timing protocol differs from its public pin.")
    if evidence.controller_manifest(primary) != evidence.controller_manifest(revision):
        raise ValueError("The benchmark transport and verification sources must match the early controls.")
    return revision


def receipts(job):
    return [json.loads(p.read_bytes()) for p in sorted(ATTEMPTS.glob(job.key + "-*.json"))]


def validate(job, rec, revision, qualified, early):
    evidence.verify_job(job, rec, revision, qualified)
    start = datetime.fromisoformat(rec["started_utc"]).timestamp()
    end = datetime.fromisoformat(rec["finished_utc"]).timestamp()
    if not FIRST <= start < end <= study.END:
        raise ValueError("Late control outside the recorded terminal window.")
    r = rec["result"]
    if r["timing"]["order"] != early["timing"]["order"] or rec["source_revision"] != early["code_revision"]:
        raise ValueError("Early and late sources or execution order differ.")


def load_closed(primary_saved, revision):
    saved = {}
    gap = False
    for width, seed in CASES:
        job = study.Job("historical", width, seed)
        raw_path = RECORDS / (job.key + ".json")
        if not raw_path.is_file():
            gap = True
            continue
        if gap:
            raise ValueError("A late control is missing from the frozen order.")
        data = raw_path.read_bytes()
        rec = json.loads(data)
        validate(job, rec, revision, primary_saved[job.qualification]["result"], primary_saved[job]["result"])
        matches = [a for a in receipts(job) if a.get("outcome") in ("saved", "recovered")
                   and a.get("raw_sha256") == evidence.sha(data)
                   and a.get("producing_attempt_id") == rec["producing_attempt_id"]]
        if len(matches) != 1:
            raise ValueError("The late result requires exactly one matching closing receipt.")
        saved[job] = rec
    return saved


def submit(job, revision, qualified, cache_only):
    token = uuid.uuid4().hex
    path = ATTEMPTS / (job.key + "-" + token + ".json")
    receipt = dict(attempt_id=token, key=job.key, campaign_revision=revision, started_utc=collect.now(),
                   cache_only=cache_only, outcome="started")
    collect.put(path, receipt)
    try:
        proc = collect.transport(job, revision, token, qualified, cache_only)
        if proc is None:
            receipt.update(outcome="paused_before_submit", finished_utc=collect.now())
        else:
            receipt.update(exit_code=proc.returncode, stderr_sha256=evidence.sha(proc.stderr))
            if cache_only and proc.returncode == 66:
                receipt.update(outcome="cache_absent", finished_utc=collect.now())
            elif proc.returncode:
                raise RuntimeError(f"Remote control returned {proc.returncode}")
            else:
                if re.search(rb"/Users/|/root/|/home/|(?:GPU|MIG)-[0-9a-fA-F]{8}-|PRIVATE KEY", proc.stdout):
                    raise ValueError("Returned control contains private identifiers.")
                return {"token": token, "envelope": json.loads(proc.stdout)}
    except Exception as exc:
        receipt.update(outcome="transport_unconfirmed", error_type=type(exc).__name__, finished_utc=collect.now())
        raise
    finally:
        collect.put(path, receipt)
    return None


def save_return(job, item, revision, qualified, early):
    token, envelope = item["token"], item["envelope"]
    rec, origin = envelope["record"], envelope["origin"]
    path = ATTEMPTS / (job.key + "-" + token + ".json")
    receipt = json.loads(path.read_bytes())
    try:
        if origin not in ("computed", "cached") or (origin == "computed" and token != rec["producing_attempt_id"]):
            raise ValueError("Return origin differs from its receipt.")
        if not any(a["attempt_id"] == rec["producing_attempt_id"] and not a["cache_only"] for a in receipts(job)):
            raise ValueError("The remote cache producer has no original submission receipt.")
        validate(job, rec, revision, qualified, early)
    except Exception as exc:
        failure_path = OUT / "failures" / (job.key + "-" + token + ".json")
        collect.put(failure_path, rec)
        receipt.update(outcome="failed_gate", error_type=type(exc).__name__, finished_utc=collect.now(),
                       failure_record_sha256=evidence.sha(failure_path.read_bytes()))
        collect.put(path, receipt)
        raise
    data = evidence.canonical(rec) + b"\n"
    receipt.update(outcome="saved" if origin == "computed" else "recovered", raw_sha256=evidence.sha(data),
                   producing_attempt_id=rec["producing_attempt_id"], finished_utc=collect.now())
    collect.put(path, receipt)
    collect.atomic(RECORDS / (job.key + ".json"), data)


def collect_one(width, seed, revision, early_saved, open_for_work):
    job = ShortControl("historical", width, seed)
    normal = study.Job("historical", width, seed)
    qualified, early = early_saved[normal.qualification]["result"], early_saved[normal]["result"]
    inbox = collect.STATE / "bookend" / (job.key + ".received.json")
    prior = receipts(job)
    if any(a["outcome"] == "failed_gate" for a in prior):
        raise ValueError("A failed late control requires review.")
    if inbox.is_file():
        item = json.loads(inbox.read_bytes())
    else:
        producers = [a for a in prior if not a["cache_only"] and a["outcome"] != "paused_before_submit"]
        item = submit(job, revision, qualified, cache_only=True) if producers else None
        if item is None:
            if not open_for_work or collect.MARKER.exists() or time.time() + job.limit + 15 >= study.END:
                return False
            if len(producers) >= 2:
                raise RuntimeError("The late control exhausted its submission bound.")
            item = submit(job, revision, qualified, cache_only=False)
            if item is None:
                return False
        collect.put(inbox, item)
    save_return(job, item, revision, qualified, early)
    return True


def write_pairs(saved, early_saved):
    rows = []
    for job, rec in saved.items():
        early, late = early_saved[job]["result"], rec["result"]
        a, b = early["timing"]["median_rows_per_second"], late["timing"]["median_rows_per_second"]
        rows.append(dict(width=job.width, seed=job.seed, early_start_utc=early["started_utc"],
                         late_start_utc=late["started_utc"], early_split_rows_s=a[study.chain.SPLIT],
                         early_fused_rows_s=a[study.chain.FUSED], late_split_rows_s=b[study.chain.SPLIT],
                         late_fused_rows_s=b[study.chain.FUSED], early_gain_percent=evidence.effect(early),
                         late_gain_percent=evidence.effect(late), gain_change_pp=evidence.effect(late)-evidence.effect(early)))
    if rows:
        collect.atomic(OUT / "comparisons.csv", csv_bytes(tuple(rows[0]), rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Collect only when the time boundary permits.")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    primary = evidence.checked_pin()
    revision = checked_revision(primary)
    with collect.lab.worker_lock(collect.STATE):
        early = evidence.load_saved(primary)
        state = json.loads(collect.SUMMARY.read_bytes())
        allowed = (FIRST <= time.time() < study.END and state["historical_timing_pairs"] == 9
                   and state["state"] in ("complete", "window closed to new submissions", "closed"))
        for width, seed in CASES:
            if not args.run or (RECORDS / f"historical-w{width}-s{seed}.json").is_file():
                continue
            try:
                if not collect_one(width, seed, revision, early, allowed):
                    break
            except Exception:
                if args.publish:
                    collect.publish(f"Preserve the stopped late H100 control at width {width}, seed {seed}")
                raise
            saved = load_closed(early, revision)
            write_pairs(saved, early)
            if args.publish:
                collect.publish(f"Record late H100 repeat at width {width}, seed {seed}")
        saved = load_closed(early, revision)
        if args.publish and args.run and ATTEMPTS.exists():
            collect.publish("Save the late H100 control boundary")
        print(f"Verified late controls: {len(saved)}/{len(CASES)}.")


if __name__ == "__main__":
    main()
