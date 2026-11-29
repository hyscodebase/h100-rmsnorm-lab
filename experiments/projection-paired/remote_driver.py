"""Execute one registered job under the outer SSH lock and durably cache its record."""

from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def device_snapshot():
    fields = (
        "name",
        "driver_version",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.free",
        "memory.total",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "clocks.sm",
        "clocks.mem",
    )
    snapshot = {
        "utc": utc(),
        "source": "nvidia-smi",
        "units": ["name", "version", "%", "%", "MiB", "MiB", "MiB", "W", "W", "C", "MHz", "MHz"],
    }
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        values = next(csv.reader(proc.stdout.splitlines(), skipinitialspace=True), [])
        snapshot["exit_code"] = proc.returncode
        if proc.returncode == 0 and len(values) == len(fields):
            snapshot["values"] = dict(zip(fields, values))
    except (OSError, subprocess.TimeoutExpired) as exc:
        snapshot["error_type"] = type(exc).__name__
    return snapshot


def save(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        json.dump(value, handle, separators=(",", ":"), allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    q = json.loads(Path("request.json").read_bytes())
    key = q["key"]
    if not re.fullmatch(r"(historical-q|historical|qualify|paired)-w[0-9]+-s[0-9]+", key):
        raise ValueError("Invalid unit identity")
    for revision in (q["source_revision"], q["campaign_revision"]):
        if not re.fullmatch("[a-f0-9]{40}", revision):
            raise ValueError("Invalid revision")
    if not re.fullmatch("[a-f0-9]{32}", q["attempt_id"]):
        raise ValueError("Invalid attempt identity")
    directory = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "h100-rmsnorm-lab"
        / "projection-paired-20261129"
        / q["campaign_revision"]
    )
    directory.mkdir(exist_ok=True, parents=True)
    cached = directory / (key + ".json")
    identity = {
        k: q[k]
        for k in (
            "key",
            "source_revision",
            "campaign_revision",
            "qualification_sha256",
            "manifest_sha256",
            "controller_manifest_sha256",
            "driver_sha256",
        )
    }
    if digest(Path(__file__).read_bytes()) != q["driver_sha256"]:
        raise ValueError("Executing transport driver differs from the public pin")
    if cached.exists():
        record = json.loads(cached.read_bytes())
        if any(record[k] != v for k, v in identity.items()):
            raise ValueError("Cached source or qualification differs")
        print(json.dumps({"origin": "cached", "record": record}, separators=(",", ":"), allow_nan=False))
        return
    if q["cache_only"]:
        raise SystemExit(66)
    if (
        digest(json.dumps(q["manifest"], sort_keys=True, separators=(",", ":")).encode())
        != q["manifest_sha256"]
    ):
        raise ValueError("Manifest identity differs")
    for name, expected in q["manifest"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or digest(path.read_bytes()) != expected:
            raise ValueError("Transferred source does not match its registered bytes")
    if (
        q["qualification_sha256"]
        and digest(Path("qualified.json").read_bytes()) != q["qualification_sha256"]
    ):
        raise ValueError("Transferred numerical qualification differs")
    if time.time() + q["limit"] + 6 >= q["end_epoch"]:
        raise SystemExit(73)
    cmd = [sys.executable, q["entry"], "--seed", str(q["seed"]), "--asset-dir", sys.argv[1]]
    if q["width_argument"]:
        cmd.extend(["--downstream-width", str(q["width"])])
    if q["qualification_sha256"]:
        cmd.extend(["--qualified", "qualified.json"])
    before = device_snapshot()
    record = {
        **identity,
        "producing_attempt_id": q["attempt_id"],
        "started_utc": utc(),
        "before_gpu": before,
    }
    started = time.monotonic()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "BENCH_REVISION": q["source_revision"]},
    )
    try:
        out, err = process.communicate(timeout=q["limit"])
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            out, err = process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            out, err = process.communicate()
    record.update(
        finished_utc=utc(),
        elapsed_seconds=time.monotonic() - started,
        exit_code=process.returncode,
        stderr_bytes=len(err),
        stderr_sha256=digest(err),
    )
    record["after_gpu"] = device_snapshot()
    if process.returncode:
        diagnostic = directory / (key + "-" + q["attempt_id"] + ".log")
        diagnostic.write_bytes(err)
        lines = err.decode(errors="replace").strip().splitlines()
        last = lines[-1] if lines else "No error text returned"
        last = re.sub(r"(?:/[^\s:]+|(?:GPU|MIG)-[0-9a-fA-F-]+)", "[redacted]", last)
        record.update(status="failed", failure=last[:900], result=None)
    else:
        result = json.loads(out)
        record.update(status="measured", result=result)
    save(cached, record)
    print(json.dumps({"origin": "computed", "record": record}, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
