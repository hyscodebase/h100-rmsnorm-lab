"""Transfer immutable source, verify receipts and collect the registered shape grid."""
import argparse
from datetime import datetime
from functools import lru_cache
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time
import uuid

import design as d
sys.path.insert(0, str(d.ROOT / "experiments/projection-paired"))
import collect as io_utils
import evidence as ev
import projection_chain_report as checks

STATE = d.ROOT / ".lab/vram-scaling"
RAW = d.ARTIFACT / "raw"
PIN = d.ARTIFACT / "source-pin.json"
MARKER = STATE / "paused"


def read(path):
    return json.loads(path.read_bytes())


@lru_cache
def sources():
    pin = read(PIN)
    sha = pin["revision"]
    files = {name: ev.blob(sha, name) for name in d.SOURCES}
    manifest = {name: ev.sha(data) for name, data in files.items()}
    if manifest != pin["manifest"] or any((d.ROOT / n).read_bytes() != b for n, b in files.items()):
        raise ValueError("Checkout or manifest differs from benchmark source")
    if any(ev.sha(ev.blob(sha, name)) != expected or ev.sha((d.ROOT / name).read_bytes()) != expected
           for name, expected in pin["controller"].items()):
        raise ValueError("Collection controller differs from its registered revision")
    return sha, manifest, files


def transfer(rows, width, seed, attempt, qualification, cache_only):
    revision, manifest, files = sources()
    request = dict(rows=rows, width=width, seed=seed, revision=revision, attempt=attempt,
                   manifest=manifest, qualification_sha256=ev.sha(qualification) if qualification else None,
                   cache_only=cache_only)
    items = {**files, "request.json": ev.canonical(request)}
    if qualification:
        items["qualified.json"] = qualification
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, contents in items.items():
            header = tarfile.TarInfo(name)
            header.size = len(contents)
            archive.addfile(header, io.BytesIO(contents))
    host = io_utils.git("config", "--local", "--get", "rmsnorm.host")
    setup = io_utils.git("config", "--local", "--get", "rmsnorm.setup")
    assets = str(Path(setup).parent / ".rmsnorm-vllm-0.10.0")
    script = '''set -eu
umask 077
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tar -xzf - -C "$work"
exec 9>"${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock"
flock -x -n -E 75 9
. "$1" >&2
cd "$work"
python3 experiments/vram-scaling/remote.py "$2"
'''
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
           "ConnectTimeout=12", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
           host, shlex.join(["bash", "-c", script, "bench", setup, assets])]
    return subprocess.run(cmd, input=data.getvalue(), capture_output=True, timeout=740)


def qualification_bytes(rows, width, seed):
    if seed == d.QUAL:
        return None
    record = read(RAW / "records" / (d.key(rows, width, d.QUAL) + ".json"))
    if record["status"] != "measured" or not record["result"]["gate_passed"]:
        raise ValueError("Timing requires the passing qualification from this shape")
    return ev.canonical(record["result"])


def validate(rows, width, seed, record, qualification):
    revision, manifest, _ = sources()
    if (record["key"] != d.key(rows, width, seed) or record["revision"] != revision or
            record["source_manifest_sha256"] != ev.sha(ev.canonical(manifest)) or
            record["qualification_sha256"] != (ev.sha(qualification) if qualification else None)):
        raise ValueError("Shape, pin, manifest or qualification mismatch")
    start = datetime.fromisoformat(record["started_utc"]).timestamp()
    end = datetime.fromisoformat(record["finished_utc"]).timestamp()
    if not d.START <= start <= end <= d.END:
        raise ValueError("Computation outside the two-hour window")
    if record["status"] != "measured":
        if record["status"] not in ("oom", "error", "timeout") or not record["exit_code"]:
            raise ValueError("Invalid failure status")
        return
    result = record["result"]
    if (record["exit_code"] or not start <= datetime.fromisoformat(result["started_utc"]).timestamp()
            <= datetime.fromisoformat(result["finished_utc"]).timestamp() <= end):
        raise ValueError("Inner benchmark clock or exit code differs")
    with d.row_count(rows):
        anchor = read(d.chain.ANCHOR)
        checks.verify_record(result, seed, anchor, manifest, revision, workload=d.workload(width))
    if not result["gate_passed"] or (seed != d.QUAL and result["effect"] is None):
        raise ValueError("Four-output or post-timing equality failed")


def run_one(rows, width, seed):
    key = d.key(rows, width, seed)
    dest = RAW / "records" / (key + ".json")
    qual = qualification_bytes(rows, width, seed)
    if dest.exists():
        record = read(dest)
        validate(rows, width, seed, record, qual)
        return record
    attempts = RAW / "attempts"
    prior = [read(p) for p in sorted(attempts.glob(key+"-*.json"))]
    cache_only = bool(prior)
    for _ in range(4):
        if not cache_only and (MARKER.exists() or time.time() >= d.END - 8):
            raise StopIteration("window closed")
        submitted = [a for a in prior if not a["cache_only"] and a["status"] != "lock_busy"]
        if len(submitted) >= 2 and not cache_only:
            raise RuntimeError("Two previous submissions require inspection for " + key)
        token = uuid.uuid4().hex
        receipt = {"attempt": token, "key": key, "started_utc": io_utils.now(),
                   "cache_only": cache_only, "status": "submitted"}
        receipt_path = attempts / (key + "-" + token + ".json")
        io_utils.put(receipt_path, receipt)
        print(receipt["started_utc"], "recover" if cache_only else "start", key, flush=True)
        reply = transfer(rows, width, seed, token, qual, cache_only)
        receipt.update(finished_utc=io_utils.now(), transport_exit=reply.returncode,
                       stderr_sha256=ev.sha(reply.stderr), stderr_bytes=len(reply.stderr))
        if reply.returncode:
            receipt["status"] = {66: "cache_absent", 75: "lock_busy", 73: "closed"}.get(reply.returncode,"transport_unconfirmed")
            io_utils.put(receipt_path, receipt)
            prior.append(receipt)
            if reply.returncode in (66, 75, 255):
                cache_only = reply.returncode == 255 or (reply.returncode == 75 and cache_only)
                if reply.returncode != 66:
                    time.sleep(5)
                continue
            if reply.returncode == 73:
                raise StopIteration("remote deadline")
            raise RuntimeError(f"{key}: SSH exit {reply.returncode}")
        if re.search(rb"/Users/|/root/|/home/|(?:GPU|MIG)-[0-9a-fA-F]{8}-|PRIVATE KEY", reply.stdout):
            raise ValueError("Review private fields in the envelope")
        item = json.loads(reply.stdout)
        record = item["record"]
        if not (item["origin"] == "computed" and record["attempt"] == token or
                item["origin"] == "cached" and any(a["attempt"] == record["attempt"] for a in prior)):
            raise ValueError("The remote result has no known producing attempt")
        try:
            validate(rows, width, seed, record, qual)
        except Exception:
            io_utils.put(RAW / "rejected" / (key+"-"+token+".json"), record)
            receipt.update(status="rejected", producing_attempt=record.get("attempt"))
            io_utils.put(receipt_path, receipt)
            raise
        data = ev.canonical(record) + b"\n"
        receipt.update(status="closed", producing_attempt=record["attempt"],
                       record_sha256=ev.sha(data), origin=item["origin"])
        io_utils.put(receipt_path, receipt)
        io_utils.atomic(dest, data)
        print(io_utils.now(), "saved", key, record["status"], flush=True)
        return record
    raise RuntimeError("Unconfirmed transport for " + key)


def memory(record):
    if record["status"] != "measured":
        raise ValueError("Unusable memory observation: " + record["status"])
    sensor = record["result"]["qualification_nvml"]
    slots = [s["values"] for s in sensor["slots"] if s["status"] == "sampled"
             and s["values"]["vram_used_mib"] is not None and s["values"]["vram_total_mib"]]
    totals = {s["vram_total_mib"] for s in slots}
    if sensor["observer_error"] or len(totals) != 1:
        raise ValueError("Missing or inconsistent NVML calibration")
    return max(s["vram_used_mib"] for s in slots), totals.pop()


def calibrate(width):
    a, total = memory(run_one(d.BASE, width, d.QUAL))
    b, total_b = memory(run_one(d.MID, width, d.QUAL))
    if total != total_b:
        raise ValueError("Device capacity changed")
    rows = d.selected_rows(d.BASE, a, d.MID, b, total)
    while rows > d.MID:
        rec = run_one(rows, width, d.QUAL)
        if rec["status"] != "oom":
            break
        rows -= 256
    if rows <= d.MID:
        raise ValueError("No large shape qualified")
    c, total_c = memory(rec)
    if total != total_c:
        raise ValueError("Device capacity changed")
    chosen = rows
    if not d.BAND[0] <= c / total <= d.BAND[1]:
        adjust = min(rows + 256, d.selected_rows(d.MID, b, rows, c, total))
        if adjust != rows:
            alt = run_one(adjust, width, d.QUAL)
            if alt["status"] != "oom":
                v, cap = memory(alt)
                if cap == total and abs(v / cap - d.TARGET) < abs(c / cap - d.TARGET):
                    chosen = adjust
    return chosen


def shape_order(high, index):
    w, v = d.WIDTHS
    order = [(high[v],v), (d.BASE,w), (d.MID,v), (high[w],w), (d.BASE,v), (d.MID,w)]
    offset = index % len(order)
    return order[offset:] + order[:offset]


def run():
    STATE.mkdir(parents=True, exist_ok=True)
    with io_utils.lab.worker_lock(STATE):
        for rows in (d.BASE, d.MID):
            for width in d.WIDTHS:
                run_one(rows, width, d.QUAL)
        high = {width: calibrate(width) for width in d.WIDTHS}
        io_utils.put(d.ARTIFACT / "high-shapes.json", high)
        for i, seed in enumerate(d.SEEDS):
            for rows, width in shape_order(high, i):
                if MARKER.exists() or time.time() >= d.END - 8:
                    return
                path = RAW / "records" / (d.key(rows, width, seed) + ".json")
                if not path.exists():
                    prior = list((RAW / "records").glob(f"r{rows}-w{width}-s*.json"))
                    elapsed = []
                    for p in prior:
                        record = read(p)
                        if record["status"] == "measured" and record["result"].get("timing"):
                            elapsed.append((datetime.fromisoformat(record["finished_utc"]) -
                                            datetime.fromisoformat(record["started_utc"])).total_seconds())
                    projected = min(elapsed) if elapsed else 104
                    if d.END - time.time() < projected + 7:
                        print("Closed before a full matched checkpoint could fit", flush=True)
                        return
                rec = run_one(rows, width, seed)
                if rec["status"] != "measured":
                    if rec["status"] == "timeout" and time.time() >= d.END - 12:
                        return
                    raise ValueError("Unusable timing record " + rec["key"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args()
    try:
        run()
    except StopIteration as exc:
        print(str(exc), flush=True)
