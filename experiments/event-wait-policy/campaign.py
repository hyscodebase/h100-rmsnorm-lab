"""Collect finite event-wait policy comparisons with pause and recovery."""
import argparse
from datetime import datetime
from functools import lru_cache
import io
import math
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
OUT = ROOT / "results/event-wait-policy"
PIN = OUT / "source-pin.json"
STATE = ROOT / ".lab/event-wait-policy"
OLD_VALIDATE = original.validate
OLD_KEY = original.d.key
MODE = "spin"


def key(mode, rows, width, seed):
    return OLD_KEY(rows, width, seed) + "-" + mode


def select_mode(mode):
    global MODE
    if mode not in PLAN["modes"]:
        raise ValueError("Unregistered instrumentation mode")
    MODE = mode
    original.d.key = lambda rows, width, seed: key(MODE, rows, width, seed)

original.d.START = datetime.fromisoformat(PLAN["start_utc"]).timestamp()
original.d.END = math.inf if PLAN["end_utc"] is None else datetime.fromisoformat(PLAN["end_utc"]).timestamp()
original.d.QUAL = PLAN["qualification_seed"]
original.d.SEEDS = tuple(PLAN["timing_seeds"])
original.d.ARTIFACT = OUT
original.STATE = STATE
original.RAW = OUT / "raw"
original.MARKER = STATE / "paused"
CONTROL_NAMES = tuple("experiments/event-wait-policy/" + n for n in
                      ("PLAN.md", "plan.json", "campaign.py", "remote.py", "unit.py"))
LEGACY_CONTROLLER = "65b4652f829844b9f40c12d1c9aaaba06f7455d1"
UNCHANGED_NAMES = tuple("experiments/event-wait-policy/" + name for name in
                        ("PLAN.md", "plan.json", "remote.py", "unit.py"))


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
    template = PLAN["instrumentation_path"]
    instrumented = original.ev.blob(PLAN["instrumentation_revision"], template)
    if (original.ev.sha(instrumented) != PLAN["instrumentation_sha256"] or
            original.ev.sha((ROOT / template).read_bytes()) != PLAN["instrumentation_sha256"]):
        raise ValueError("Frozen instrumentation template differs")
    additions = {name: original.ev.blob(rev, name) for name in CONTROL_NAMES}
    return rev, controls, benchmark, manifest, {**files, template: instrumented, **additions}


@lru_cache
def controller_for_revision(revision):
    current, controls, _, _, _ = campaign_sources()
    if revision == current:
        return controls
    if revision != LEGACY_CONTROLLER:
        raise ValueError("Unregistered legacy controller")
    legacy = {name: original.ev.blob(LEGACY_CONTROLLER, name) for name in CONTROL_NAMES}
    if any(legacy[name] != original.ev.blob(current, name) for name in UNCHANGED_NAMES):
        raise ValueError("Legacy measurement or protocol sources differ")
    return {name: original.ev.sha(data) for name, data in legacy.items()}


def transfer(rows, width, seed, attempt, qualification, cache_only):
    campaign, controller, revision, manifest, files = campaign_sources()
    request = dict(rows=rows, width=width, seed=seed, attempt=attempt, revision=revision,
                   campaign_revision=campaign, controller=controller, manifest=manifest,
                   qualification_sha256=original.ev.sha(qualification) if qualification else None,
                   cache_only=cache_only, mode=MODE,
                   instrumentation_manifest={PLAN["instrumentation_path"]: PLAN["instrumentation_sha256"]})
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
python3 experiments/event-wait-policy/remote.py "$2"
"""
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=10", "-o",
           "ServerAliveCountMax=3", host, shlex.join(["bash", "-c", script, "bench", setup, assets])]
    return subprocess.run(cmd, input=archive.getvalue(), capture_output=True, timeout=740)


def validate(rows, width, seed, record, qualification):
    controls = controller_for_revision(record.get("campaign_revision"))
    template = {PLAN["instrumentation_path"]: PLAN["instrumentation_sha256"]}
    if (record.get("mode") != MODE
            or record.get("controller_manifest_sha256") != original.ev.sha(original.ev.canonical(controls))
            or record.get("instrumentation_manifest_sha256") != original.ev.sha(original.ev.canonical(template))):
        raise ValueError("Event-wait transport identity differs")
    OLD_VALIDATE(rows, width, seed, record, qualification)
    if record["status"] != "measured":
        return
    result = record["result"]
    verify_diagnostics(result, MODE)
    if qualification is not None:
        qualified = json.loads(qualification)
        if qualified["event_wait"]["policy"] != MODE:
            raise ValueError("Qualification belongs to another event policy")
    other = "blocking" if MODE == "spin" else "spin"
    partner = original.RAW / "records" / (key(other, rows, width, seed) + ".json")
    if partner.is_file():
        mate = original.read(partner)
        if mate["status"] == "measured":
            previous = mate["result"]
            for field in ("environment", "asset", "gemm", "source_sha256", "code_revision"):
                if result[field] != previous[field]:
                    raise ValueError("Matched policies differ for " + field)
            for field in ("source_fingerprints", "capture_audits"):
                if result["numerical"][field] != previous["numerical"][field]:
                    raise ValueError("Matched policies differ for " + field)
            if seed != PLAN["qualification_seed"] and result["timing"]["order"] != previous["timing"]["order"]:
                raise ValueError("Matched backend order differs")


original.sources = benchmark_sources
original.transfer = transfer
original.validate = validate


def verify_diagnostics(result, mode):
    diagnostic = result["diagnostics"]
    if diagnostic["mode"] != "instrumented":
        raise ValueError("Both policies require the same instrumentation")
    policy = result["event_wait"]
    expected = {"enable_timing": True, "blocking": mode == "blocking", "interprocess": False}
    if (policy["policy"] != mode or not policy["end_event_requests"]
            or any(request != expected for request in policy["end_event_requests"])):
        raise ValueError("Requested end-event constructor flags differ")
    windows = diagnostic["windows"]
    timing = result["timing"]
    if timing is None:
        if windows:
            raise ValueError("Qualification contains measured traces")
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
    for rows, width in PLAN["shapes"]:
        for mode in PLAN["modes"]:
            yield mode, rows, width, PLAN["qualification_seed"]
    yield from (tuple(job) for job in PLAN["primary"])
    yield from (tuple(job) for job in PLAN["optional"])


def run():
    campaign_sources()
    STATE.mkdir(parents=True, exist_ok=True)
    with original.io_utils.lab.worker_lock(STATE):
        for mode, rows, width, seed in jobs():
            select_mode(mode)
            if original.MARKER.exists():
                print("Paused after the last saved checkpoint", flush=True)
                return
            if time.time() >= original.d.END - 8:
                print("Collection window closed", flush=True)
                return
            record = original.run_one(rows, width, seed)
            if record["status"] != "measured":
                if record["status"] == "timeout":
                    return
                raise ValueError("Failed checkpoint " + record["key"])
    print("All registered event-wait policy units completed", flush=True)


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
        sys.path.insert(0, str(HERE))
        import report
        report.build()
        return
    if args.resume:
        original.MARKER.unlink(missing_ok=True)
    try:
        run()
    except StopIteration as exc:
        print(str(exc), flush=True)


if __name__ == "__main__":
    main()
