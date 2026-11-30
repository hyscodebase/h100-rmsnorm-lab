"""Collect finite wait-policy/replay comparisons with source-pinned recovery."""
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
import factorial_contract as contract
from sustained_report import protocol as counter_protocol

PLAN = json.loads((HERE / "plan.json").read_bytes())
OUT = ROOT / "results/wait-replay-factorial"
PIN = OUT / "source-pin.json"
STATE = ROOT / ".lab/wait-replay-factorial"
OLD_VALIDATE = original.validate
OLD_KEY = original.d.key
MODE = "A"


def key(mode, rows, width, seed):
    return OLD_KEY(rows, width, seed) + "-" + mode


def select_mode(mode):
    global MODE
    if mode not in PLAN["modes"]:
        raise ValueError("Unregistered factorial arm")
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
CONTROL_NAMES = tuple("experiments/wait-replay-factorial/" + n for n in
                      ("PLAN.md", "plan.json", "campaign.py", "remote.py", "unit.py", "factorial_contract.py"))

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
                   cache_only=cache_only, mode=MODE)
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
python3 experiments/wait-replay-factorial/remote.py "$2"
"""
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=10", "-o",
           "ServerAliveCountMax=3", host, shlex.join(["bash", "-c", script, "bench", setup, assets])]
    return subprocess.run(cmd, input=archive.getvalue(), capture_output=True, timeout=PLAN["transport_timeout_seconds"])


def validate(rows, width, seed, record, qualification):
    current, controls, _, _, _ = campaign_sources()
    if (record.get("mode") != MODE or record.get("campaign_revision") != current
            or record.get("controller_manifest_sha256") != original.ev.sha(original.ev.canonical(controls))):
        raise ValueError("Factorial transport identity differs")
    configuration = arm_configuration(MODE, rows, width)
    with contract.runtime(configuration, original.d, original.d.chain.base, counter_protocol):
        OLD_VALIDATE(rows, width, seed, record, qualification)
        if record["status"] != "measured":
            return
        result = record["result"]
        verify_diagnostics(result, MODE, rows, width)
        verify_configuration(result, MODE, rows, width, seed)
        if qualification is not None:
            qualified = json.loads(qualification)
            verify_diagnostics(qualified, MODE, rows, width)
            verify_configuration(qualified, MODE, rows, width, PLAN["qualification_seed"])
        for other in PLAN["modes"]:
            if other == MODE:
                continue
            partner = original.RAW / "records" / (key(other, rows, width, seed) + ".json")
            if not partner.is_file():
                continue
            mate = original.read(partner)
            if mate["status"] != "measured":
                continue
            previous = mate["result"]
            for field in ("environment", "asset", "gemm", "source_sha256", "code_revision"):
                if result[field] != previous[field]:
                    raise ValueError("Matched factorial arms differ for " + field)
            for field in ("source_fingerprints", "capture_audits"):
                if result["numerical"][field] != previous["numerical"][field]:
                    raise ValueError("Matched factorial arms differ for " + field)
            if seed != PLAN["qualification_seed"] and result["timing"]["order"] != previous["timing"]["order"]:
                raise ValueError("Matched backend order differs")


def arm_configuration(mode, rows, width):
    return contract.configuration(PLAN, mode, rows, width)


def expected_contract(mode, rows, width=4096):
    return arm_configuration(mode, rows, width)["replay_contract"]


def verify_configuration(result, mode, rows, width, seed):
    configuration = arm_configuration(mode, rows, width)
    expected = configuration["replay_contract"]
    if result["configuration_contract"] != configuration or result["replay_contract"] != expected:
        raise ValueError("Factorial configuration contract differs")
    probes = result["qualification_replay_checks"]
    if seed != PLAN["qualification_seed"]:
        if probes:
            raise ValueError("A timing record contains qualification probes")
        return
    backends = (original.d.chain.REFERENCE, *original.d.chain.BACKENDS)
    if [probe["backend"] for probe in probes] != list(backends):
        raise ValueError("Qualification did not exercise every graph backend")
    for probe in probes:
        checks = result["numerical"]["graph_checks"][probe["backend"]]
        if (probe["requested_replays"] != 1 or probe["executed_replays"] != expected["replays_per_stream_per_burst"]
                or probe["streams"] != expected["streams"]
                or probe["normalized_rows"] != expected["normalized_rows_per_burst"]
                or not math.isfinite(probe["cuda_ms"]) or probe["cuda_ms"] <= 0
                or probe["post_graph_checks_sha256"] != original.ev.sha(original.ev.canonical(checks))):
            raise ValueError("Qualification replay exercise differs")


original.sources = benchmark_sources
original.transfer = transfer
original.validate = validate


def verify_diagnostics(result, mode, rows, width):
    configuration = arm_configuration(mode, rows, width)
    diagnostic = result["diagnostics"]
    if (diagnostic["mode"] != "window_only"
            or diagnostic["burst_cpu"] is not None or diagnostic["burst_stages"] is not None):
        raise ValueError("Every factorial arm requires native bursts with window-only CPU accounting")
    policy = result["event_wait"]
    expected = configuration["end_event_constructor"]
    if (policy["policy"] != configuration["wait_policy"] or not policy["end_event_requests"]
            or any(request != expected for request in policy["end_event_requests"])):
        raise ValueError("Requested end-event constructor flags differ")
    windows = diagnostic["windows"]
    timing = result["timing"]
    if timing is None:
        if windows:
            raise ValueError("Qualification contains measured windows")
        return
    if len(windows) != 8 or len(timing["blocks"]) != 4:
        raise ValueError("The four warm-up and four measured windows are required")
    for index, window in enumerate(windows):
        block = timing["blocks"][index // 2]
        expected = block if index % 2 else block["warmup"]
        if (window["sequence"] != index or window["kind"] != ("measured" if index % 2 else "warmup")
                or window["minimum_seconds"] != (configuration["measured_period_seconds"] if index % 2 else configuration["warmup_seconds"])
                or any(window[f] != expected[f] for f in ("wall_seconds", "cuda_ms", "normalized_rows"))
                or "trace" in window or window["native_burst_before"] is not True
                or window["native_burst_after"] is not True):
            raise ValueError("Window-only observation differs from scientific timing")
        contract.verify_envelopes(window, expected, window["kind"])


def jobs():
    for rows, width in PLAN["shapes"]:
        for mode in PLAN["modes"]:
            yield mode, rows, width, PLAN["qualification_seed"]
    yield from (tuple(job) for job in PLAN["primary"])
    yield from (tuple(job) for job in PLAN["optional"])


def verify_selection_evidence():
    contract.require_registered(PLAN)
    revision = PLAN["selection"]["reviewed_source_revision"]
    contents = []
    for name in ("summary.json", "primary.csv", "source-pin.json"):
        path = ROOT / "results/replay-strategy" / name
        data = path.read_bytes()
        if data != original.ev.blob(revision, str(path.relative_to(ROOT))):
            raise ValueError("Local replay selection evidence differs from reviewed Git revision: " + name)
        contents.append(data)
    return contract.verify_selection_evidence(PLAN, *contents)


def run():
    contract.require_registered(PLAN)
    queue = contract.verify_queue(PLAN)
    if list(jobs()) != queue:
        raise ValueError("Dispatched jobs differ from verified queue")
    verify_selection_evidence()
    campaign_sources()
    STATE.mkdir(parents=True, exist_ok=True)
    with original.io_utils.lab.worker_lock(STATE):
        for mode, rows, width, seed in queue:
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
    print("All registered wait-replay-factorial units completed", flush=True)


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
        contract.require_registered(PLAN)
        original.MARKER.unlink(missing_ok=True)
    try:
        run()
    except StopIteration as exc:
        print(str(exc), flush=True)


if __name__ == "__main__":
    main()
