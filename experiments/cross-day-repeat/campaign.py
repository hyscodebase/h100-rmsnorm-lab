"""Collect exact cross-day repeats with saved receipts and a fixed closing time."""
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
OUT = ROOT / "results/cross-day-repeat"
PIN = OUT / "source-pin.json"
STATE = ROOT / ".lab/cross-day-repeat"
OLD_VALIDATE = original.validate
original.d.START = datetime.fromisoformat(PLAN["start_utc"]).timestamp()
original.d.END = datetime.fromisoformat(PLAN["end_utc"]).timestamp()
original.d.ARTIFACT = OUT
original.STATE = STATE
original.RAW = OUT / "raw"
original.MARKER = STATE / "paused"
CONTROL_NAMES = tuple("experiments/cross-day-repeat/" + n for n in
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
    return rev, controls, benchmark, manifest, {**files, **additions}


def transfer(rows, width, seed, attempt, qualification, cache_only):
    campaign, controller, revision, manifest, files = campaign_sources()
    request = dict(rows=rows, width=width, seed=seed, attempt=attempt, revision=revision,
                   campaign_revision=campaign, controller=controller, manifest=manifest,
                   qualification_sha256=original.ev.sha(qualification) if qualification else None,
                   cache_only=cache_only)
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
python3 experiments/cross-day-repeat/remote.py "$2"
"""
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=10", "-o",
           "ServerAliveCountMax=3", host, shlex.join(["bash", "-c", script, "bench", setup, assets])]
    return subprocess.run(cmd, input=archive.getvalue(), capture_output=True, timeout=740)


def historical(rows, width, seed):
    path = ROOT / "results/vram-scaling/raw/records" / (original.d.key(rows, width, seed) + ".json")
    record = original.read(path)
    if record["status"] != "measured" or not record["result"]["gate_passed"]:
        raise ValueError("Missing usable historical case")
    return record["result"]


def validate(rows, width, seed, record, qualification):
    campaign, controls, _, _, _ = campaign_sources()
    if (record.get("campaign_revision") != campaign or
            record.get("controller_manifest_sha256") != original.ev.sha(original.ev.canonical(controls))):
        raise ValueError("Campaign transport identity differs")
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


original.sources = benchmark_sources
original.transfer = transfer
original.validate = validate


def jobs():
    yield from ((rows, width, PLAN["qualification_seed"]) for rows, width in PLAN["qualification_shapes"])
    for index, seed in enumerate(PLAN["timing_seeds"]):
        shapes = PLAN["initial_order"]
        shift = index % len(shapes)
        for rows, width in shapes[shift:] + shapes[:shift]:
            yield rows, width, seed


def run():
    campaign_sources()
    STATE.mkdir(parents=True, exist_ok=True)
    with original.io_utils.lab.worker_lock(STATE):
        for rows, width, seed in jobs():
            if original.MARKER.exists():
                print("Paused after the last saved checkpoint", flush=True)
                return
            if time.time() >= original.d.END - 8:
                print("Collection window closed", flush=True)
                return
            dest = original.RAW / "records" / (original.d.key(rows, width, seed) + ".json")
            if not dest.exists():
                older = original.read(ROOT / "results/vram-scaling/raw/records" / dest.name)
                estimate = (datetime.fromisoformat(older["finished_utc"]) -
                            datetime.fromisoformat(older["started_utc"])).total_seconds()
                if original.d.END - time.time() < estimate + 15:
                    print("Insufficient time for the next complete case", flush=True)
                    return
            record = original.run_one(rows, width, seed)
            if record["status"] != "measured":
                if record["status"] == "timeout":
                    return
                raise ValueError("Failed checkpoint " + record["key"])
    print("All registered matched repeats completed", flush=True)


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
