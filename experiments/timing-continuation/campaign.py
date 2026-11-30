"""Collect the three resumed diagnostic units with durable mode-aware receipts."""
import argparse
from datetime import datetime
from functools import lru_cache
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/vram-scaling"))
import runner as original

PLAN = json.loads((HERE / "plan.json").read_bytes())
OUT = ROOT / "results/timing-continuation"
PIN = OUT / "source-pin.json"
STATE = ROOT / ".lab/timing-continuation"
OLD_VALIDATE = original.validate
OLD_KEY = original.d.key
MODE = "original"


def key(mode, rows, width, seed):
    return OLD_KEY(rows, width, seed) + "-" + mode


def select_mode(mode):
    global MODE
    if mode not in PLAN["modes"]:
        raise ValueError("Unregistered instrumentation mode")
    MODE = mode
    original.d.key = lambda rows, width, seed: key(MODE, rows, width, seed)

original.d.START = datetime.fromisoformat(PLAN["start_utc"]).timestamp()
original.d.END = float("inf") if PLAN["end_utc"] is None else datetime.fromisoformat(PLAN["end_utc"]).timestamp()
original.d.ARTIFACT = OUT
original.STATE = STATE
original.RAW = OUT / "raw"
original.MARKER = STATE / "paused"
CONTROL_NAMES = tuple("experiments/timing-continuation/" + n for n in
                      ("PLAN.md", "plan.json", "campaign.py", "remote.py"))


@lru_cache
def benchmark_sources():
    pin = original.read(original.PIN)
    revision = pin["revision"]
    files = {name: original.ev.blob(revision, name) for name in original.d.SOURCES}
    manifest = {name: original.ev.sha(data) for name, data in files.items()}
    if revision != PLAN["historical_revision"] or manifest != pin["manifest"]:
        raise ValueError("Frozen historical benchmark bytes differ")
    for name, expected in pin["controller"].items():
        if (original.ev.sha(original.ev.blob(revision, name)) != expected or
                original.ev.sha((ROOT / name).read_bytes()) != expected):
            raise ValueError("Historical audit controller differs")
    return revision, manifest, files


@lru_cache
def campaign_sources():
    pin = original.read(PIN)
    rev = pin["campaign_revision"]
    controls = {name: original.ev.sha(original.ev.blob(rev, name)) for name in CONTROL_NAMES}
    if controls != pin["controller"]:
        raise ValueError("Campaign source pin differs")
    for name, digest in controls.items():
        if original.ev.sha((ROOT / name).read_bytes()) != digest:
            raise ValueError("Campaign checkout differs")
    benchmark, manifest, files = original.sources()
    if benchmark != PLAN["historical_revision"]:
        raise ValueError("Historical benchmark source differs")
    additions = {name: original.ev.blob(rev, name) for name in CONTROL_NAMES}
    return rev, controls, benchmark, manifest, {**files, **wrapper_sources(), **additions}


@lru_cache
def wrapper_sources():
    names = tuple("experiments/timing-diagnostic/" + name for name in
                  ("PLAN.md", "plan.json", "campaign.py", "remote.py", "unit.py"))
    files = {name: original.ev.blob(PLAN["wrapper_revision"], name) for name in names}
    if any((ROOT / name).read_bytes() != data for name, data in files.items()):
        raise ValueError("Historical measurement wrapper changed")
    return files


def qualification_bytes(rows, width, seed):
    if seed == PLAN["qualification_seed"]:
        raise ValueError("This continuation reuses qualified seed-6100 objects")
    name = "results/timing-diagnostic/raw/records/" + key(MODE, rows, width, PLAN["qualification_seed"]) + ".json"
    data = original.ev.blob(PLAN["qualification_revision"], name)
    if (ROOT / name).read_bytes() != data:
        raise ValueError("Reused qualification differs from published bytes")
    record = json.loads(data)
    result = record["result"]
    if (record["status"] != "measured" or not result["gate_passed"]
            or result["diagnostics"]["mode"] != MODE
            or result["seed"] != PLAN["qualification_seed"]):
        raise ValueError("Unusable reused qualification")
    return original.ev.canonical(result)


def transfer(rows, width, seed, attempt, qualification, cache_only):
    campaign, controller, revision, manifest, files = campaign_sources()
    request = dict(rows=rows, width=width, seed=seed, attempt=attempt, revision=revision,
                   campaign_revision=campaign, controller=controller, manifest=manifest,
                   qualification_sha256=original.ev.sha(qualification) if qualification else None,
                   cache_only=cache_only, mode=MODE, wrapper_revision=PLAN["wrapper_revision"],
                   wrapper={name: original.ev.sha(data) for name, data in wrapper_sources().items()})
    payload = {**files, "request.json": original.ev.canonical(request)}
    if qualification:
        payload["qualified.json"] = qualification
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, data in payload.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    host = original.io_utils.git("config", "--local", "--get", "rmsnorm.host")
    setup = original.io_utils.git("config", "--local", "--get", "rmsnorm.setup")
    assets = str(Path(setup).parent / ".rmsnorm-vllm-0.10.0")
    script = """set -eu
umask 077
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tar -xzf - -C "$work"
exec 9>"${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock"
flock -x -n -E 75 9
. "$1" >&2
cd "$work"
python3 experiments/timing-continuation/remote.py "$2"
"""
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=10", "-o",
           "ServerAliveCountMax=3", host, shlex.join(["bash", "-c", script, "bench", setup, assets])]
    return subprocess.run(cmd, input=archive.getvalue(), capture_output=True, timeout=740)


def historical(rows, width, seed):
    path = ROOT / "results/vram-scaling/raw/records" / (OLD_KEY(rows, width, seed) + ".json")
    record = original.read(path)
    if record["status"] != "measured" or not record["result"]["gate_passed"]:
        raise ValueError("Missing usable historical case")
    return record["result"]


def validate(rows, width, seed, record, qualification):
    campaign, controls, _, _, _ = campaign_sources()
    if record.get("mode") != MODE:
        raise ValueError("Instrumentation mode differs")
    if (record.get("campaign_revision") != campaign or
            record.get("controller_manifest_sha256") != original.ev.sha(original.ev.canonical(controls))):
        raise ValueError("Campaign transport identity differs")
    wrapper = {name: original.ev.sha(data) for name, data in wrapper_sources().items()}
    if (record.get("wrapper_revision") != PLAN["wrapper_revision"]
            or record.get("wrapper_manifest_sha256") != original.ev.sha(original.ev.canonical(wrapper))):
        raise ValueError("Historical wrapper identity differs")
    OLD_VALIDATE(rows, width, seed, record, qualification)
    if record["status"] != "measured":
        return
    now = record["result"]
    old = historical(rows, width, seed)
    for field in ("environment", "asset", "gemm", "source_sha256", "code_revision"):
        if now[field] != old[field]:
            raise ValueError("Historical comparison differs for " + field)
    for field in ("source_fingerprints", "capture_audits"):
        if now["numerical"][field] != old["numerical"][field]:
            raise ValueError("Historical comparison differs for " + field)
    if seed != PLAN["qualification_seed"] and now["timing"]["order"] != old["timing"]["order"]:
        raise ValueError("Backend order differs from historical case")
    verify_diagnostics(now, MODE)


original.sources = benchmark_sources
original.transfer = transfer
original.validate = validate
original.qualification_bytes = qualification_bytes


def verify_diagnostics(result, mode):
    diagnostic = result["diagnostics"]
    if diagnostic["mode"] != mode:
        raise ValueError("Inner mode differs")
    windows = diagnostic["windows"]
    timing = result["timing"]
    if mode == "original" or timing is None:
        if windows:
            raise ValueError("Unmeasured or original mode contains traces")
        return
    if len(windows) != 8:
        raise ValueError("The four warm-up and four measured windows are required")
    for index, window in enumerate(windows):
        block = timing["blocks"][index // 2]
        expected = block if index % 2 else block["warmup"]
        if (window["sequence"] != index or window["kind"] != ("measured" if index % 2 else "warmup")
                or window["minimum_seconds"] != (original.d.PERIOD if index % 2 else original.d.chain.base.WARMUP_S)
                or any(window[f] != expected[f] for f in ("wall_seconds", "cuda_ms", "normalized_rows"))
                or len(window["trace"]) != len(expected["bursts"])):
            raise ValueError("Diagnostic window differs from scientific timing")
        for trace, burst in zip(window["trace"], expected["bursts"], strict=True):
            ticks = [trace[n] for n in ("call_start_ns", "body_start_ns", "after_begin_ns", "after_enqueue_ns",
                      "after_end_record_ns", "after_sync_ns", "after_elapsed_ns", "call_end_ns")]
            start_s = trace["call_start_ns"] / 1_000_000_000 - window["origin_perf_counter_s"]
            end_s = trace["call_end_ns"] / 1_000_000_000 - window["origin_perf_counter_s"]
            if (start_s < burst["start_s"] - 0.000001 or end_s > burst["end_s"] + 0.000001
                    or any(b < a for a, b in zip(ticks, ticks[1:])) or trace["cuda_ms"] != burst["cuda_ms"]
                    or trace["repeats"] != original.d.chain.base.BURST_REPLAYS
                    or trace["thread_cpu_ns"] < 0 or trace["process_cpu_ns"] < 0
                    or any(v < 0 for v in trace["rusage"].values())):
                raise ValueError("Invalid burst instrumentation")


def jobs():
    yield from (tuple(job) for job in PLAN["primary"])


def save_reused_qualifications():
    entries = []
    for mode, rows, width, seed in jobs():
        select_mode(mode)
        payload = qualification_bytes(rows, width, seed)
        name = key(mode, rows, width, PLAN["qualification_seed"]) + ".json"
        original.io_utils.atomic(OUT / "reused-qualifications" / name, payload + bytes([10]))
        entries.append(dict(file=name, mode=mode, rows=rows, width=width,
                            qualification_revision=PLAN["qualification_revision"],
                            qualification_sha256=original.ev.sha(payload),
                            wrapper_revision=PLAN["wrapper_revision"]))
    original.io_utils.put(OUT / "reused-qualifications.json", entries)


def run():
    campaign_sources()
    save_reused_qualifications()
    STATE.mkdir(parents=True, exist_ok=True)
    with original.io_utils.lab.worker_lock(STATE):
        for mode, rows, width, seed in jobs():
            select_mode(mode)
            if original.MARKER.exists():
                print("Paused after the last saved checkpoint", flush=True)
                return
            record = original.run_one(rows, width, seed)
            if record["status"] != "measured":
                raise ValueError("Failed checkpoint " + record["key"])
    print("All three continuation units completed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_mutually_exclusive_group(required=True)
    for name in ("run", "pause", "resume", "report"):
        actions.add_argument("--" + name, action="store_true")
    args = ap.parse_args()
    if args.pause:
        STATE.mkdir(parents=True, exist_ok=True)
        original.MARKER.touch()
        return
    if args.report:
        subprocess.run([sys.executable, str(HERE / "report.py")], check=True)
        return
    if args.resume:
        original.MARKER.unlink(missing_ok=True)
    try:
        run()
    except StopIteration as exc:
        print(str(exc), flush=True)


if __name__ == "__main__":
    main()
