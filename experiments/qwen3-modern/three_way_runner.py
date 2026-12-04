"""Run native, stock-through-wrapper and replacement on the registered Dolly batches."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from runner import DOLLY_SHA256, HERE, now, sensor, sha, transfer_schedule, write

sys.path.insert(0, str(HERE.parent / "current-vllm-qualification"))
from gpu_lock import acquire, INHERITED_FD

ARMS = ("native", "stock", "candidate")
PERMUTATIONS = tuple(itertools.permutations(ARMS))
# Interleave models at every step. Every cell occupies each period once in four seeds.
CELLS = (
    ("qwen3", "eager"), ("mistral", "graph"), ("qwen3", "graph"), ("mistral", "eager"),
)
STOPPING = False


def request_stop(signum, frame):
    global STOPPING
    STOPPING = True


def work(first_seed, seeds):
    specs = {}
    for _, spec in itertools.islice(transfer_schedule(focus_512=True), 4):
        lane, model, *_ = spec["name"].split("-")
        specs[model, lane] = spec
    for offset in range(seeds):
        for period in range(4):
            cell = (offset + period) % 4
            yield {"spec": specs[CELLS[cell]], "seed": first_seed + offset,
                   "arm_order": list(PERMUTATIONS[(offset + cell) % len(PERMUTATIONS)])}


def read(path):
    return json.loads(path.read_text())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "runtime", "model", "mistral-model", "dataset", "cuda-toolkit",
                 "cuda-compat", "compiler-bin"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="Assigned NVIDIA H100 UUID")
    parser.add_argument("--cutoff", type=float, required=True, help="Hard stop, UTC Unix epoch seconds")
    parser.add_argument("--source", required=True, help="Identifier of staged immutable source")
    parser.add_argument("--first-seed", type=int, default=9600)
    parser.add_argument("--seeds", type=int, default=60, help="Number of seeds per model/mode")
    args = parser.parse_args()
    if args.seeds < 1 or not math.isfinite(args.cutoff):
        parser.error("supply a positive number of seeds and a finite absolute deadline")
    args.root = args.root.resolve()
    args.stop = args.root / "paused"
    args.cutoff_utc = datetime.fromtimestamp(args.cutoff, timezone.utc).isoformat()
    return args


def environment(args):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpu, CUDA_HOME=str(args.cuda_toolkit),
               CC=str(args.compiler_bin / "x86_64-conda-linux-gnu-gcc"),
               CXX=str(args.compiler_bin / "x86_64-conda-linux-gnu-g++"),
               TRITON_LIBCUDA_PATH=str(args.cuda_compat),
               TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    env["PATH"] = os.pathsep.join(map(str, (args.cuda_toolkit / "bin", args.runtime.parent,
                                          args.compiler_bin, env.get("PATH", ""))))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(args.cuda_compat), env.get("LD_LIBRARY_PATH"))))
    return env


def register(args, rows):
    if sha(args.dataset) != DOLLY_SHA256:
        raise ValueError("Dolly corpus checksum differs from the registered revision")
    source_files = ("three_way_runner.py", "native_worker.py", "runner.py", "transfer_worker.py",
                    "transfer_patch.py", "worker.py", "modern_patch.py", "gpu_state.py")
    entry = {"work": rows, "schema": 1, "cutoff_utc": args.cutoff_utc, "source": args.source,
             "files": {name: sha(HERE / name) for name in source_files},
             "gpu": args.gpu, "runtime": str(args.runtime), "cuda_toolkit": str(args.cuda_toolkit),
             "cuda_compat": str(args.cuda_compat), "compiler_bin": str(args.compiler_bin),
             "model": str(args.model), "mistral_model": str(args.mistral_model),
             "dataset_sha256": DOLLY_SHA256}
    path = args.root / "registration.json"
    if path.exists():
        if read(path) != entry:
            raise ValueError("Resume requires the original sources, deadline, devices, paths and schedule")
    else:
        write(path, entry)
    return sha(path)


class StopBoundary(Exception):
    pass


def check_boundary(args, reserve=0):
    if STOPPING or args.stop.exists():
        raise StopBoundary("paused")
    if time.time() >= args.cutoff - reserve:
        raise StopBoundary("deadline")


def status(args, state, **context):
    write(args.root / "status.json", {"state": state, "utc": now(), "cutoff_utc": args.cutoff_utc,
                                      **context})


def check_device(args):
    cmd = [str(args.runtime), "-B", str(HERE / "gpu_state.py"), args.gpu]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=24)
    state = json.loads(result.stdout)
    if state["uuid"] != args.gpu or "H100" not in state["name"] or state["processes"]:
        raise RuntimeError("The assigned H100 must be idle before launching independent workers")


def stop_group(process):
    # The leader may already have exited while a compiler or engine child still runs.
    process.poll()
    try:
        os.killpg(process.pid, signal.SIGTERM)
        end = time.monotonic() + 3
        while time.monotonic() < end:
            process.poll()
            os.killpg(process.pid, 0)
            time.sleep(0.1)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)


def retain_incomplete(stem):
    files = list(stem.parent.glob(stem.name + ".*"))
    if files:
        dest = stem.parent / "attempts" / f"{stem.name}-{time.time_ns()}"
        dest.mkdir(parents=True)
        for path in files:
            path.rename(dest / path.name)


def checked_result(stem):
    exit_path = stem.with_suffix(".exit.json")
    if not exit_path.exists():
        return None
    metadata = read(exit_path)
    if metadata["returncode"] == 0:
        result_path = stem.with_suffix(".json")
        if sha(result_path) != metadata["sha256"]:
            raise ValueError(f"Arm checksum mismatch at {stem}")
        return read(result_path)
    return None


def run_arm(args, row, arm, stem, registration_hash, env):
    record = checked_result(stem)
    if record is not None:
        return record
    check_boundary(args, reserve=90)
    retain_incomplete(stem)
    spec, seed = row["spec"], row["seed"]
    worker = HERE / ("native_worker.py" if arm == "native" else "transfer_worker.py")
    model = args.mistral_model if spec["model_id"].startswith("mistralai/") else args.model
    until = min(time.time() + 18 * 60, args.cutoff - 12)
    cmd = [str(args.runtime), "-B", str(worker), "--arm", arm, "--spec", json.dumps(spec),
           "--seed", str(seed), "--model", str(model), "--dataset", str(args.dataset),
           "--result", str(stem.with_suffix(".json")), "--cutoff", str(until), "--stop", str(args.stop),
           "--schedule-hash", registration_hash, "--source-id", args.source, "--model-id", spec["model_id"],
           "--model-revision", spec["model_revision"], "--dataset-sha256", DOLLY_SHA256]
    # GNU timeout enforces the arm deadline even if the coordinating process disappears.
    cmd = ["timeout", "--kill-after=3s", f"{max(1, int(until - time.time()))}s", *cmd]
    launched = now()
    with stem.with_suffix(".log").open("x") as log, sensor(
        stem.with_suffix(".csv"), stem.with_suffix(".sensor.stderr"), args.gpu
    ):
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True, env=env, pass_fds=(int(env[INHERITED_FD]),))
        try:
            write(stem.with_suffix(".start.json"), {"utc": launched, "pgid": process.pid,
                                                    "case": spec["name"], "seed": seed, "arm": arm})
            while process.poll() is None and time.time() < until:
                if STOPPING or args.stop.exists():
                    break
                time.sleep(0.25)
        finally:
            stop_group(process)
    result_path = stem.with_suffix(".json")
    digest = sha(result_path) if result_path.is_file() else None
    write(stem.with_suffix(".exit.json"), {"utc": now(), "returncode": process.returncode, "sha256": digest})
    if process.returncode or digest is None:
        check_boundary(args, reserve=20)
        raise RuntimeError(f"Unsuccessful {arm} worker, see {stem}.log")
    return read(result_path)


def triple(row, records, hashes):
    spec, seed = row["spec"], row["seed"]
    receipt = {"case": spec["name"], "seed": seed, "arm_order": row["arm_order"], "result_hashes": hashes}
    identity = ("model_id", "model_revision", "rms_epsilon", "dataset_sha256", "text_chars")
    shared = (*identity, "text_hash", "dolly_row_indices_sha256", "input_hash", "output_hash")
    for arm, record in records.items():
        if record["status"] != "measured":
            return {**receipt, "status": record["status"], "arm": arm, "reason": record.get("reason")}
        if record["arm"] != arm or record["seed"] != seed or record["spec"] != spec:
            raise ValueError(f"Arm result differs from registration: {arm}, seed {seed}")
    if {r["output_hash"] for r in records.values()} != {records["stock"]["output_hash"]}:
        return {**receipt, "status": "cross_process_output_rejection"}
    if any(len({r[field] for r in records.values()}) != 1 for field in shared):
        return {**receipt, "status": "cross_process_input_rejection"}
    stock = records["stock"]
    if any(stock[field] != spec[field] for field in identity):
        raise ValueError("Worker model or dataset identity differs from schedule")
    rates = {}
    for arm, record in records.items():
        period, = record["periods"]
        runs = period["runs"]
        if (period["arm"] != arm or len(runs) != spec["repeats"]
                or any(r["arm"] != arm or r["output_hash"] != stock["output_hash"]
                       or r["output_lengths"] != [spec["output"]] * spec["requests"]
                       or not math.isfinite(r["wall_s"]) or r["wall_s"] <= 0 for r in runs)):
            raise ValueError(f"Incomplete timed repetition evidence for {arm}")
        rates[arm] = spec["requests"] * spec["output"] * len(runs) / sum(r["wall_s"] for r in runs)
        if not math.isclose(rates[arm], period["output_tokens_per_s"], rel_tol=1e-10):
            raise ValueError(f"Timing checksum mismatch for {arm}")
    gains = {f"{a}_vs_{b}": 100 * (rates[a] / rates[b] - 1)
             for a, b in (("stock", "native"), ("candidate", "stock"), ("candidate", "native"))}
    return {**receipt, **{k: stock[k] for k in shared}, "status": "measured", "rates": rates,
            "gains_pct": gains, "gain_pct": gains["candidate_vs_stock"]}


def run(args):
    rows = list(work(args.first_seed, args.seeds))
    registration_hash = register(args, rows)
    counts = Counter()
    final = "schedule_exhausted"
    try:
        status(args, "waiting_for_previous_gpu_work")
        check_boundary(args, reserve=90)
        with acquire() as host_lock:
            check_device(args)
            env = {**environment(args), INHERITED_FD: str(host_lock.fd)}
            for row in rows:
                check_boundary(args, reserve=10)
                spec, seed = row["spec"], row["seed"]
                unit = args.root / "units" / f"{spec['name']}-s{seed}"
                unit.mkdir(parents=True, exist_ok=True)
                receipt_path = unit / "receipt.json"
                records, hashes = {}, {}
                existing = read(receipt_path) if receipt_path.exists() else None
                for index, arm in enumerate(row["arm_order"]):
                    stem = unit / f"{index:02d}-{arm}"
                    if existing and not stem.with_suffix(".exit.json").exists():
                        raise ValueError(f"Missing checkpoint of closed triple: {stem}")
                    status(args, "running", seed=seed, case=spec["name"], arm=arm,
                           arm_number=index + 1, arms=3, counts=dict(counts))
                    record = run_arm(args, row, arm, stem, registration_hash, env)
                    if record["schedule_hash"] != registration_hash or record["source_id"] != args.source:
                        raise ValueError(f"Worker provenance mismatch at {stem}")
                    records[arm] = record
                    hashes[arm] = sha(stem.with_suffix(".json"))
                    if record["status"] != "measured":
                        break
                receipt = triple(row, records, hashes)
                if existing is None:
                    write(receipt_path, {"utc": now(), **receipt})
                elif {k: v for k, v in existing.items() if k != "utc"} != receipt:
                    raise ValueError(f"Closed triple differs from its archived arms: {unit}")
                counts[receipt["status"]] += 1
                print(spec["name"], seed, receipt["status"], receipt.get("gains_pct"), flush=True)
                if receipt["status"] != "measured":
                    final = "requires_diagnosis"
                    break
    except StopBoundary as boundary:
        final = str(boundary)
    except Exception as error:
        final = "requires_diagnosis"
        write(args.root / "coordinator-error.json", {"utc": now(), "reason": str(error)})
        raise
    finally:
        counts = Counter(read(p)["status"] for p in args.root.glob("units/*/receipt.json"))
        write(args.root / "summary.json", {"utc": now(), "counts": dict(counts),
                                           "registered_triples": len(rows)})
        status(args, final, counts=dict(counts), registered_triples=len(rows))


def main():
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    with (args.root / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
