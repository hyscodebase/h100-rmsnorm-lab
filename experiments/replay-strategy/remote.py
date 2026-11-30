"""Execute one policy checkpoint with a finite process timeout and durable receipt."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/vram-scaling"))
import design as d
import remote as original
from remote_driver import digest, save, utc

PLAN = json.loads((HERE / "plan.json").read_bytes())
d.QUAL = PLAN["qualification_seed"]
d.SEEDS = tuple(PLAN["timing_seeds"])


def execute(assets):
    request = json.loads(Path("request.json").read_bytes())
    rows, width, seed = (request[k] for k in ("rows", "width", "seed"))
    mode = request["mode"]
    if mode not in PLAN["modes"]:
        raise ValueError("Unregistered mode")
    if [rows, width] not in PLAN["shapes"] or seed not in (
        PLAN["qualification_seed"], *PLAN["timing_seeds"]
    ):
        raise ValueError("Unregistered shape or seed")
    for value in (request["revision"], request["campaign_revision"]):
        if not re.fullmatch("[a-f0-9]{40}", value):
            raise ValueError("Invalid revision")
    if request["revision"] != PLAN["historical_revision"]:
        raise ValueError("Benchmark revision differs from historical source")
    if not re.fullmatch("[a-f0-9]{32}", request["attempt"]):
        raise ValueError("Invalid attempt")
    expected_controllers = {
        "experiments/replay-strategy/" + n
        for n in ("PLAN.md", "plan.json", "campaign.py", "remote.py", "unit.py", "replay_contract.py")
    }
    controls = request["controller"]
    if set(controls) != expected_controllers:
        raise ValueError("Transport manifest has unexpected files")
    template = {PLAN["instrumentation_path"]: PLAN["instrumentation_sha256"]}
    if request["instrumentation_manifest"] != template:
        raise ValueError("Instrumentation manifest differs")
    manifests = (request["manifest"], template, controls)
    if set(request["manifest"]) != set(d.SOURCES):
        raise ValueError("Benchmark manifest differs")
    for manifest in manifests:
        for name, expected in manifest.items():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or digest((ROOT / p).read_bytes()) != expected:
                raise ValueError("Transported source differs")
    qual = digest(Path("qualified.json").read_bytes()) if seed != d.QUAL else None
    if qual != request["qualification_sha256"]:
        raise ValueError("Qualification differs")
    identity = {
        "key": d.key(rows, width, seed) + "-" + mode, "mode": mode, "revision": request["revision"],
        "campaign_revision": request["campaign_revision"],
        "source_manifest_sha256": digest(json.dumps(request["manifest"], sort_keys=True, separators=(",", ":")).encode()),
        "controller_manifest_sha256": digest(json.dumps(controls, sort_keys=True, separators=(",", ":")).encode()),
        "qualification_sha256": qual,
        "instrumentation_manifest_sha256": digest(json.dumps(template, sort_keys=True, separators=(",", ":")).encode()),
    }
    directory = (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                 / "h100-rmsnorm-lab" / PLAN["study_id"] / request["campaign_revision"])
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (identity["key"] + ".json")
    if dest.exists():
        record = json.loads(dest.read_bytes())
        if any(record.get(k) != v for k, v in identity.items()):
            raise ValueError("Cached identity differs")
        print(json.dumps({"origin": "cached", "record": record}, separators=(",", ":")))
        return
    if request["cache_only"]:
        raise SystemExit(66)
    from datetime import datetime
    start = datetime.fromisoformat(PLAN["start_utc"]).timestamp()
    end = None if PLAN["end_utc"] is None else datetime.fromisoformat(PLAN["end_utc"]).timestamp()
    if time.time() < start or end is not None and time.time() >= end - 8:
        raise SystemExit(73)
    before = original.snapshot()
    if before.get("compute_processes"):
        raise SystemExit(75)
    record = {**identity, "attempt": request["attempt"], "started_utc": utc(), "before": before}
    budget = 700 if end is None else max(1, min(700, int(end - time.time() - 5)))
    cmd = [sys.executable, str(HERE / "unit.py"), "--rows", str(rows), "--width", str(width),
           "--seed", str(seed), "--assets", assets]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
        env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "BENCH_REVISION": request["revision"], "REPLAY_STRATEGY": mode})
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=budget)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
    record.update(finished_utc=utc(), after=original.snapshot(), exit_code=process.returncode,
                  stderr_sha256=digest(stderr), stderr_bytes=len(stderr))
    if process.returncode:
        log = stderr.decode(errors="replace")
        status = "timeout" if timed_out else "oom" if "out of memory" in log.lower() else "error"
        (directory / (identity["key"] + "-" + request["attempt"] + ".log")).write_bytes(stderr)
        message = log.strip().splitlines()[-1] if log.strip() else ""
        message = re.sub(r"(?:/[^\s:]+|(?:GPU|MIG)-[0-9a-fA-F-]+)", "[redacted]", message)
        record.update(status=status, diagnostic=message[:550])
    else:
        record.update(status="measured", result=json.loads(stdout))
    save(dest, record)
    print(json.dumps({"origin": "computed", "record": record}, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    execute(sys.argv[1])
