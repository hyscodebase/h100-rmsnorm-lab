"""Collect and publish one H100 checkpoint at a time until the registered cutoff."""

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

import evidence as ev
import study
import tables

sys.path.insert(0, str(study.ROOT))
import lab

ROOT = study.ROOT
STATE = ROOT / ".lab/projection-paired"
BRANCH = "codex/h100-projection-paired-20261129"
DRIVER = "experiments/projection-paired/remote_driver.py"
MARKER = STATE / "paused"
PROGRESS = ev.OUT / "PROGRESS.md"
SUMMARY = ev.OUT / "summary.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put(path, value):
    atomic(path, ev.canonical(value) + b"\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=55).strip()


def verify_destination():
    url = git("remote", "get-url", "--push", "origin").removesuffix(".git")
    if git("branch", "--show-current") != BRANCH or url not in {
        "https://github.com/hyscodebase/h100-rmsnorm-lab",
        "git@github.com:hyscodebase/h100-rmsnorm-lab",
    }:
        raise ValueError("The publishing destination differs from the study branch")


def publish(title):
    verify_destination()
    path = str(ev.OUT.relative_to(ROOT))
    if git("status", "--porcelain", "--", path):
        git("add", "--", path)
        git("commit", "--only", "-m", title, "--", path)
    git("push", "origin", f"HEAD:refs/heads/{BRANCH}")


def report(saved, next_job, state):
    data = ev.summarize(saved)
    data.update(
        state=state, next_unit=next_job.key if next_job else None, cutoff_utc=study.PLAN["window_end_utc"]
    )
    put(SUMMARY, data)
    atomic(ev.OUT / "comparisons.csv", tables.comparison_table(data))
    atomic(ev.OUT / "periods.csv", tables.period_table(saved))
    r = data["resources"]
    lines = [
        "# H100 paired projection measurements",
        "",
        f"State: **{state}**. Accepted {len(saved)} checkpoints, including {data['historical_timing_pairs']}/9 historical timing pairs. "
        f"Complete six-width seeds: {len(data['complete_seed_contrasts_pp'])}.",
        f"Measured paired windows: {r['measured_windows']}. Coordinated CUDA events: {r['coordinated_cuda_seconds'] / 60:.2f} min. "
        f"Measured wall time: {r['measured_wall_seconds'] / 60:.2f} min. In-window NVML samples: {r['in_window_nvml_samples']}.",
        "",
        "## Fresh historical controls",
        "",
        "| Width | Seed | Original gain | Repeat gain | Difference (pp) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in data["rows"]:
        if row["kind"] == "historical":
            lines.append(
                f"| {row['width']:,} | [{row['seed']}](raw/records/{row['key']}.json) | "
                f"{row['original_gain_percent']:+.3f}% | {row['gain_percent']:+.3f}% | {row['gain_change_pp']:+.3f} |"
            )
    lines += [
        "",
        "## Common-seed fused throughput gain over the split chain",
        "",
        "| Seed | " + " | ".join(f"{w:,}" for w in study.WIDTHS) + " | 4,096 minus 12,288 (pp) |",
        "| ---: | " + " | ".join("---:" for _ in study.WIDTHS) + " | ---: |",
    ]
    by_seed = {}
    for row in data["rows"]:
        if row["kind"] == "paired":
            by_seed.setdefault(row["seed"], {})[row["width"]] = row
    for seed, values in by_seed.items():
        cells = []
        for width in study.WIDTHS:
            value = values.get(width)
            cells.append(
                f"[{value['gain_percent']:+.3f}%](raw/records/{value['key']}.json)" if value else "—"
            )
        contrast = data["complete_seed_contrasts_pp"].get(seed)
        lines.append(
            f"| {seed} | "
            + " | ".join(cells)
            + " | "
            + (f"{contrast:+.3f}" if contrast is not None else "—")
            + " |"
        )
    if data["median_contrast_pp"] is not None:
        lines += [
            "",
            f"Median primary contrast across complete seeds: {data['median_contrast_pp']:+.3f} percentage points.",
        ]
    lines += [
        "",
        "The original timing controls use six-second periods. Fresh paired timings use 48-second periods. "
        "Each group uses its own matched split and fused baselines. "
        "Diagnostic sample coverage and all device fields are available in each timing record.",
        "",
        "[Registered plan](../../experiments/projection-paired/PLAN.md) · [Machine-readable results](summary.json) · "
        "[Paired comparisons CSV](comparisons.csv) · [Period-level CSV](periods.csv) · "
        "[Original periods and device readings](raw/records) · [Submission receipts](raw/attempts) · "
        "[Tracking issue](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/68)",
        "",
    ]
    atomic(PROGRESS, "\n".join(lines).encode())
    return data


def transport(job, revision, attempt, qualification, cache_only):
    source, manifest = ev.expected_source(job, revision)
    legacy_entry = "experiments/rmsnorm-residual/vllm/projection_chain_run.py"
    entry = legacy_entry if job.is_historical else "experiments/projection-paired/study.py"
    qual = ev.canonical(qualification) if qualification is not None else None
    request = dict(
        key=job.key,
        width=job.width,
        seed=job.seed,
        entry=entry,
        source_revision=source,
        campaign_revision=revision,
        manifest=manifest,
        manifest_sha256=ev.sha(ev.canonical(manifest)),
        controller_manifest_sha256=ev.sha(ev.canonical(ev.controller_manifest(revision))),
        driver_sha256=ev.controller_manifest(revision)[DRIVER],
        qualification_sha256=ev.sha(qual) if qual is not None else None,
        attempt_id=attempt,
        width_argument=not (job.is_historical and job.width == 4096),
        cache_only=cache_only,
        end_epoch=int(study.END),
        limit=job.limit,
    )
    payload = io.BytesIO()

    def add(archive, name, value):
        info = tarfile.TarInfo(name)
        info.size = len(value)
        archive.addfile(info, io.BytesIO(value))

    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, digest in manifest.items():
            data = ev.blob(source, name)
            if ev.sha(data) != digest:
                raise ValueError(f"Registered source for {name} differs")
            add(archive, name, data)
        add(archive, "driver.py", ev.blob(revision, DRIVER))
        add(archive, "request.json", ev.canonical(request))
        if qual is not None:
            add(archive, "qualified.json", qual)
    host = git("config", "--local", "--get", "rmsnorm.host")
    setup = git("config", "--local", "--get", "rmsnorm.setup")
    asset = str(Path(setup).parent / ".rmsnorm-vllm-0.10.0")
    script = """set -euo pipefail
umask 077
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tar -xzf - -C "$work"
exec 9>"${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock"
flock -x -n -E 75 9
. "$1" >&2
cd "$work"
python3 driver.py "$2"
"""
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        host,
        shlex.join(["bash", "-c", script, "bench", setup, asset]),
    ]
    if not cache_only and (MARKER.exists() or time.time() + job.limit + 10 >= study.END):
        return None
    return subprocess.run(cmd, input=payload.getvalue(), capture_output=True, timeout=job.limit + 35)


def finish(job, revision, qualification, receipt, path, envelope):
    origin, rec = envelope["origin"], envelope["record"]
    if origin not in ("computed", "cached") or (
        origin == "computed" and rec["producing_attempt_id"] != receipt["attempt_id"]
    ):
        raise ValueError("Unexpected result origin")
    if rec["producing_attempt_id"] != receipt["attempt_id"]:
        producer = ev.ATTEMPTS / (job.key + "-" + rec["producing_attempt_id"] + ".json")
        if not producer.is_file():
            raise ValueError("Cached producer has no local submission receipt")
    ev.verify_job(job, rec, revision, qualification)
    raw = ev.canonical(rec) + b"\n"
    receipt.update(
        producing_attempt_id=rec["producing_attempt_id"],
        raw_sha256=ev.sha(raw),
        outcome="saved" if origin == "computed" else "recovered",
        finished_utc=now(),
    )
    put(path, receipt)
    atomic(ev.RECORDS / (job.key + ".json"), raw)


def run_one(job, revision, saved):
    if MARKER.exists() or time.time() + job.limit + 15 >= study.END:
        return False
    qual = saved[job.qualification]["result"] if job.is_timing else None
    inbox = STATE / (job.key + ".received.json")
    prior = sorted(
        (json.loads(f.read_bytes()) for f in ev.ATTEMPTS.glob(job.key + "-*.json")),
        key=lambda a: a["started_utc"],
    )
    if any(a["outcome"] == "failed_gate" for a in prior):
        raise RuntimeError(f"Saved gate failure at {job.key}")
    if inbox.exists():
        item = json.loads(inbox.read_bytes())
        path = ev.ATTEMPTS / f"{job.key}-{item['attempt']}.json"
        receipt = json.loads(path.read_bytes())
        finish(job, revision, qual, receipt, path, item["envelope"])
        return True
    submitted = [a for a in prior if not a["cache_only"] and a["outcome"] != "paused_before_submit"]
    if len(submitted) >= 2 and any(a["outcome"] == "cache_absent" for a in prior):
        raise RuntimeError(f"Two submissions already exist for {job.key}")
    cache_only = bool(
        submitted
        and not any(
            a["outcome"] == "cache_absent" and a["started_utc"] > submitted[-1]["started_utc"]
            for a in prior
        )
    )
    token = uuid.uuid4().hex
    path = ev.ATTEMPTS / f"{job.key}-{token}.json"
    receipt = dict(
        attempt_id=token,
        key=job.key,
        campaign_revision=revision,
        started_utc=now(),
        outcome="started",
        cache_only=cache_only,
    )
    put(path, receipt)
    print(
        f"{receipt['started_utc']} {'Checking remote cache' if cache_only else 'Starting'} {job.key}",
        flush=True,
    )
    try:
        proc = transport(job, revision, token, qual, cache_only)
        if proc is None:
            receipt.update(outcome="paused_before_submit", finished_utc=now())
            put(path, receipt)
            return False
        receipt.update(
            exit_code=proc.returncode, stderr_bytes=len(proc.stderr), stderr_sha256=ev.sha(proc.stderr)
        )
        if proc.returncode:
            if cache_only and proc.returncode == 66:
                receipt.update(outcome="cache_absent", finished_utc=now())
                put(path, receipt)
                return False
            raise RuntimeError(f"Remote command exited {proc.returncode}")
        if re.search(rb"/Users/|/root/|/home/|(?:GPU|MIG)-[0-9a-fA-F]{8}-|PRIVATE KEY", proc.stdout):
            raise ValueError("Review private fields in the returned envelope")
        envelope = json.loads(proc.stdout)
        atomic(inbox, ev.canonical({"attempt": token, "envelope": envelope}))
        finish(job, revision, qual, receipt, path, envelope)
    except Exception as exc:
        receipt.update(
            outcome="failed_gate" if inbox.exists() else "transport_unconfirmed",
            error_type=type(exc).__name__,
            finished_utc=now(),
        )
        if inbox.exists():
            failed = json.loads(inbox.read_bytes())["envelope"]["record"]
            failed_path = ev.OUT / "raw/failures" / (job.key + "-" + token + ".json")
            put(failed_path, failed)
            receipt["failure_record_sha256"] = ev.sha(failed_path.read_bytes())
        reason = re.sub(r"(?:/[^\s:]+|(?:GPU|MIG)-[0-9a-fA-F-]+)", "[redacted]", str(exc))
        receipt["error"] = reason[:500]
        put(path, receipt)
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for action in ("run", "status", "pause", "resume", "report"):
        actions.add_argument("--" + action, action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--max-units", type=int, default=100)
    args = parser.parse_args()
    STATE.mkdir(exist_ok=True, parents=True)
    (STATE / ".worker.lock").touch(exist_ok=True)
    if args.pause:
        MARKER.touch()
        print("Paused before the next submission.")
        return
    if args.resume:
        if time.time() >= study.END:
            raise SystemExit("This collection window has ended.")
        MARKER.unlink(missing_ok=True)
        return
    revision = ev.checked_pin()
    jobs = list(study.ordered_jobs())
    if args.status or args.report:
        saved = ev.load_saved(revision)
        pending = next((j for j in jobs if j not in saved), None)
        state = (
            "complete"
            if not pending
            else "closed"
            if time.time() >= study.END
            else "paused"
            if MARKER.exists()
            else "running"
            if lab.worker_active(STATE)
            else "idle"
        )
        if args.report:
            report(saved, pending, state)
        data = ev.summarize(saved)
        print(
            json.dumps(
                {k: v for k, v in data.items() if k not in ("rows", "width_summary")}, ensure_ascii=False
            )
        )
        print(f"{state}; next={pending.key if pending else 'none'}")
        return
    if args.max_units < 1:
        parser.error("Provide a positive unit bound.")
    with lab.worker_lock(STATE):
        if args.publish:
            verify_destination()
        for i in range(args.max_units):
            saved = ev.load_saved(revision)
            pending = next((j for j in jobs if j not in saved), None)
            if not pending or MARKER.exists() or time.time() + pending.limit + 15 >= study.END:
                break
            try:
                if not run_one(pending, revision, saved):
                    break
                saved = ev.load_saved(revision)
            except Exception:
                report(saved, pending, "stopped at a recorded attempt")
                if args.publish:
                    publish(f"Record the stopped H100 attempt at {pending.key}")
                raise
            next_pending = next((j for j in jobs if j not in saved), None)
            report(saved, next_pending, "collecting" if next_pending else "complete")
            if args.publish:
                publish(f"Record audited H100 {pending.key}")
            print(f"Accepted {pending.key} ({len(saved)} checkpoints).", flush=True)
        saved = ev.load_saved(revision)
        pending = next((j for j in jobs if j not in saved), None)
        state = (
            "complete"
            if not pending
            else "paused"
            if MARKER.exists()
            else "window closed to new submissions"
            if time.time() + pending.limit + 15 >= study.END
            else "saved boundary"
        )
        report(saved, pending, state)
        if args.publish:
            publish(f"Save the paired H100 queue boundary ({len(saved)} checkpoints)")
        print(state, flush=True)


if __name__ == "__main__":
    main()
