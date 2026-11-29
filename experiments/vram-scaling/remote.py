"""Execute one named checkpoint under the reusable SSH GPU lock."""
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import design as d
sys.path.insert(0, str(d.ROOT / "experiments/projection-paired"))
from remote_driver import digest, save, utc
from sustained_sensors import Nvml


def snapshot():
    try:
        sensor = Nvml(None)
        try:
            values, errors = sensor.read()
            result = {"utc": utc(), "values": values, "errors": errors, "compute_processes": None}
            for version in ("_v3", "_v2", ""):
                try:
                    query = sensor.function("nvmlDeviceGetComputeRunningProcesses" + version,
                                            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p)
                except AttributeError:
                    continue
                count = ctypes.c_uint()
                status = query(sensor.handle, ctypes.byref(count), None)
                if status in (0, 7):
                    result["compute_processes"] = count.value
                    break
            return result
        finally:
            sensor.close()
    except (OSError, ValueError, RuntimeError) as exc:
        return {"utc": utc(), "error": type(exc).__name__}


def main():
    request = json.loads(Path("request.json").read_bytes())
    rows, width, seed, revision = (request[k] for k in ("rows", "width", "seed", "revision"))
    if (not re.fullmatch(r"[0-9a-f]{40}", revision) or width not in d.WIDTHS or
            seed not in (d.QUAL, *d.SEEDS) or not re.fullmatch(r"[0-9a-f]{32}", request["attempt"])):
        raise ValueError("Invalid checkpoint identity")
    with d.row_count(rows):
        key = d.key(rows, width, seed)
    manifest = request["manifest"]
    if set(manifest) != set(d.SOURCES) or any(digest((d.ROOT / name).read_bytes()) != expected
                                              for name, expected in manifest.items()):
        raise ValueError("The transported source manifest differs")
    qual_sha = digest(Path("qualified.json").read_bytes()) if seed != d.QUAL else None
    if qual_sha != request["qualification_sha256"]:
        raise ValueError("The qualification digest differs")
    identity = {"key": key, "revision": revision, "qualification_sha256": qual_sha,
                "source_manifest_sha256": digest(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())}
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "h100-rmsnorm-lab" / "vram-20261129" / revision
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / (key + ".json")
    if destination.exists():
        record = json.loads(destination.read_bytes())
        if any(record[k] != v for k, v in identity.items()):
            raise ValueError("Cached identity differs")
        print(json.dumps({"origin": "cached", "record": record}, separators=(",", ":")))
        return
    if request["cache_only"]:
        raise SystemExit(66)
    if not d.START <= time.time() < d.END - 8:
        raise SystemExit(73)
    before = snapshot()
    if before.get("compute_processes"):
        raise SystemExit(75)
    record = {**identity, "attempt": request["attempt"], "started_utc": utc(), "before": before}
    budget = max(1, min(700, int(d.END - time.time() - 5)))
    cmd = [sys.executable, str(d.HERE / "unit.py"), "--rows", str(rows), "--width", str(width),
           "--seed", str(seed), "--assets", sys.argv[1]]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                         env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "BENCH_REVISION": revision})
    timeout = False
    try:
        stdout, stderr = p.communicate(timeout=budget)
    except subprocess.TimeoutExpired:
        timeout = True
        os.killpg(p.pid, signal.SIGTERM)
        try:
            stdout, stderr = p.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            stdout, stderr = p.communicate()
    record.update(finished_utc=utc(), after=snapshot(), exit_code=p.returncode,
                  stderr_sha256=digest(stderr), stderr_bytes=len(stderr))
    if p.returncode:
        log = stderr.decode(errors="replace")
        reason = "timeout" if timeout else "oom" if "out of memory" in log.lower() else "error"
        (cache / (key + "-" + request["attempt"] + ".log")).write_bytes(stderr)
        message = log.strip().splitlines()[-1] if log.strip() else ""
        message = re.sub(r"(?:/[^\s:]+|(?:GPU|MIG)-[0-9a-fA-F-]+)", "[redacted]", message)
        record.update(status=reason, diagnostic=message[:550])
    else:
        record.update(status="measured", result=json.loads(stdout))
    save(destination, record)
    print(json.dumps({"origin": "computed", "record": record}, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
