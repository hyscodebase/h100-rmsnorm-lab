"""Collect release-v0.34.0 pairs on the assigned H100 with durable stop boundaries."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen3-all-day"))
from campaign import archive, assigned_gpu_is_idle, now, sensor, sha, stop_process, write


TRANSFER_MODELS = (
    ("mistral", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", 1e-5),
    ("qwen3", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", 1e-6),
)
DOLLY_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
TRANSFER_REJECTIONS = frozenset({
    "no_eligible_calls", "numerical_rejection", "configuration_rejection",
    "cross_process_output_rejection", "cross_process_text_rejection", "timing_rejection",
})


def transfer_schedule(focus_512=False):
    first_seed = 9400 if focus_512 else 9100
    for offset in range(32):
        sizes = (512,) if focus_512 else ((384,) if offset < 6 else (384, 512))
        lanes = ("eager", "graph") if offset % 2 == 0 else ("graph", "eager")
        models = TRANSFER_MODELS if offset % 2 == 0 else TRANSFER_MODELS[::-1]
        for requests in sizes:
            for label, model_id, revision, epsilon in models:
                for lane in lanes:
                    yield first_seed + offset, {
                        "name": f"{lane}-{label}-dolly-{requests}-chars160-o48",
                        "lane": lane, "requests": requests, "prompt": 64, "output": 48,
                        "repeats": 8, "target": "decode", "workload": "dolly", "text_chars": 160,
                        "attention_backend": "TRITON_ATTN", "model_id": model_id,
                        "model_revision": revision, "rms_epsilon": epsilon, "dataset_sha256": DOLLY_SHA256,
                    }


def schedule(stage="primary", focus_512=False):
    if stage == "transfer":
        yield from transfer_schedule(focus_512)
        return
    first_seed, shapes = {
        "primary": (6200, [(256, 8, 32, 16), (256, 32, 96, 10), (320, 8, 64, 12)]),
        "larger-batches": (7300, [(384, 8, 48, 12), (512, 8, 48, 12)]),
        "extended-window": (8100, [(384, 64, 48, 8), (512, 64, 48, 8)]),
    }[stage]
    for offset in range(48):
        for requests, prompt, output, repeats in shapes[:1] if stage == "primary" and offset < 3 else shapes:
            lanes = ("eager", "graph") if offset % 2 == 0 else ("graph", "eager")
            for lane in lanes:
                yield first_seed + offset, {
                    "name": f"{lane}-decode-{requests}-p{prompt}-o{output}",
                    "lane": lane, "requests": requests, "prompt": prompt,
                    "output": output, "repeats": repeats, "target": "decode",
                    "workload": "token", "attention_backend": "TRITON_ATTN",
                }


def closed_units(root):
    return [json.loads(path.read_text()) for path in sorted(root.glob("units/*/receipt.json"))]


def verified_completed_pairs(windows):
    from audit_results import audit

    accepted = set()
    rejected = set()
    digests = []
    for window in windows:
        archive_path = window / "final-evidence.tar.gz"
        with tempfile.TemporaryDirectory(prefix="h100-closed-window-") as directory:
            extracted = Path(directory)
            with tarfile.open(archive_path, "r:gz") as retained:
                retained.extractall(extracted, filter="data")
            for name in ("registration.json", "status.json"):
                if sha(extracted / name) != sha(window / name):
                    raise RuntimeError("The archived registration or terminal status differs from the live copy.")
            status = json.loads((extracted / "status.json").read_text())["state"]
            if status not in ("deadline", "schedule_exhausted", "schedule_finished_with_exclusions"):
                raise RuntimeError("A prior campaign window is not closed.")
            if digests:
                linked = json.loads((extracted / "handoff.json").read_text())
                if any(linked[f"previous_{field}"] != digests[-1][field]
                       for field in ("registration_sha256", "archive_sha256")):
                    raise RuntimeError("Prior handoff does not match the retained archive and registration.")
            reviewed = audit(extracted)
            receipts = closed_units(extracted)
            measured = {(unit["case"], unit["seed"]) for unit in receipts
                        if unit["status"] == "measured"}
            rejected.update((unit["case"], unit["seed"]) for unit in receipts
                            if unit["status"] in TRANSFER_REJECTIONS)
        if reviewed["receipts"].get("measured", 0) != len(measured) or accepted & measured:
            raise RuntimeError("Prior experiment receipts did not reconcile across windows.")
        accepted.update(measured)
        digests.append({"registration_sha256": sha(window / "registration.json"),
                        "archive_sha256": sha(archive_path),
                        "measured_pairs": len(measured)})
    return accepted, rejected, digests


def transfer_workload(spec):
    return spec.get("model_id"), spec["requests"]


def previous_transfer_rejections(root, specs):
    return {transfer_workload(specs[unit["case"], unit["seed"]]) for unit in closed_units(root)
            if unit["status"] in TRANSFER_REJECTIONS}


def update_summary(root):
    rows = closed_units(root)
    counts = Counter(row["status"] for row in rows)
    cases = defaultdict(dict)
    for row in rows:
        if row["status"] == "measured":
            cases[row["case"]][row["seed"]] = row
    comparisons = {}
    for key, eager in cases.items():
        if not key.startswith("eager-"):
            continue
        shape = key.removeprefix("eager-")
        graph = cases.get(f"graph-{shape}", {})
        overlapping = sorted(eager.keys() & graph.keys())
        paired = [seed for seed in overlapping if all(
            eager[seed][field] == graph[seed][field] for field in ("input_hash", "output_hash")
        )]
        comparisons[shape] = {
            "paired_seeds": paired,
            "digest_disagreement_seeds": sorted(set(overlapping) - set(paired)),
            "graph_minus_eager_pct_points": {
                seed: graph[seed]["gain_pct"] - eager[seed]["gain_pct"] for seed in paired
            },
        }
    gains = {name: {seed: row["gain_pct"] for seed, row in units.items()} for name, units in cases.items()}
    summary = {"updated_utc": now(), "counts": dict(counts), "cases": gains, "mode_comparisons": comparisons}
    write(root / "summary.json", summary)
    return summary


def run_arm(args, dest, spec, seed, arm, index, registration_hash, env):
    stem = dest / f"{index:02d}-{arm}"
    result_path = stem.with_suffix(".json")
    log_path = stem.with_suffix(".log")
    exit_path = stem.with_suffix(".exit.json")
    if result_path.exists() and exit_path.exists():
        recorded_exit = json.loads(exit_path.read_text())
        if recorded_exit["returncode"] == 0 and recorded_exit["sha256"] == sha(result_path):
            return json.loads(result_path.read_text())
    if log_path.exists():
        raise RuntimeError("An open or failed arm is retained in its original directory.")
    deadline = min(args.cutoff - 15, time.time() + 18 * 60)
    model = args.model
    worker = HERE / "worker.py"
    extra = []
    if "model_id" in spec:
        worker = HERE / "transfer_worker.py"
        if spec["model_id"] == TRANSFER_MODELS[0][1]:
            model = args.mistral_model
        extra = ["--model-id", spec["model_id"], "--model-revision", spec["model_revision"],
                 "--dataset-sha256", spec["dataset_sha256"]]
    cmd = [
        str(args.runtime), "-B", str(worker), "--spec", json.dumps(spec),
        "--seed", str(seed), "--arm", arm, "--model", str(model), "--dataset", str(args.dataset),
        "--result", str(result_path), "--cutoff", str(deadline), "--stop", str(args.stop),
        "--schedule-hash", registration_hash, "--source-id", args.source, *extra,
    ]
    process = None
    with log_path.open("w") as log, sensor(stem.with_suffix(".csv"), stem.with_suffix(".sensor.stderr"), args.gpu):
        try:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       start_new_session=True, env=env)
            while process.poll() is None:
                if args.stop.exists() or time.time() >= deadline:
                    stop_process(process)
                    break
                time.sleep(2)
        finally:
            stop_process(process)
    digest = sha(result_path) if result_path.is_file() else None
    write(exit_path, {"utc": now(), "returncode": process.returncode, "sha256": digest})
    if process.returncode != 0 or digest is None:
        raise RuntimeError(f"{arm} process exited with {process.returncode}. See {log_path.name}.")
    return json.loads(result_path.read_text())


def run_pair(args, dest, spec, seed, registration_hash, env):
    arm_order = ("stock", "candidate") if seed % 2 == 0 else ("candidate", "stock")
    records = {}
    for index, arm in enumerate(arm_order):
        if args.stop.exists() or args.cutoff - time.time() < 90:
            return {"status": "partial_at_boundary", "arm_order": arm_order}
        write(args.root / "status.json", {"state": "running", "utc": now(), "cutoff_utc": args.cutoff_text,
                                         "case": spec["name"], "seed": seed, "arm": arm})
        record = run_arm(args, dest, spec, seed, arm, index, registration_hash, env)
        if record["status"] != "measured":
            return {"status": record["status"], "arm": arm, "arm_order": arm_order}
        records[arm] = record
    if len({item["input_hash"] for item in records.values()}) != 1:
        return {"status": "cross_process_input_rejection", "arm_order": arm_order}
    if len({item["output_hash"] for item in records.values()}) != 1:
        return {"status": "cross_process_output_rejection", "arm_order": arm_order}
    transfer = {}
    if "model_id" in spec:
        identity = ("model_id", "model_revision", "rms_epsilon", "text_chars", "dataset_sha256")
        text_identity = ("text_hash", "dolly_row_indices_sha256")
        if (any(item[field] != spec[field] for item in records.values() for field in identity)
                or any(len({item[field] for item in records.values()}) != 1 for field in text_identity)):
            return {"status": "cross_process_text_rejection", "arm_order": arm_order}
        transfer = {field: records["stock"][field] for field in (*identity, *text_identity)}
    rates = {}
    for arm, record in records.items():
        periods = [period["output_tokens_per_s"] for period in record["periods"] if period["arm"] == arm]
        rates[arm] = statistics.median(periods)
    return {
        "status": "measured", "arm_order": arm_order, "rates": rates,
        "gain_pct": 100 * (rates["candidate"] / rates["stock"] - 1),
        "input_hash": records["stock"]["input_hash"], "output_hash": records["stock"]["output_hash"],
        "result_hashes": {arm: sha(dest / f"{i:02d}-{arm}.json") for i, arm in enumerate(arm_order)},
        **transfer,
    }


def gpu_is_idle(args):
    if not args.focus_512:
        return assigned_gpu_is_idle(args.gpu)
    command = [str(args.runtime), "-B", str(HERE / "gpu_state.py"), args.gpu]
    result = subprocess.run(command, capture_output=True, text=True, timeout=24, check=True)
    return not json.loads(result.stdout)["processes"]


def acquire_previous(args, stack):
    files = [stack.enter_context((path / "coordinator.lock").open("r+")) for path in args.predecessor]
    for handle in files:
        while time.time() < args.cutoff - 90 and not args.stop.exists():
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(5)
        else:
            return False
    while time.time() < args.cutoff - 90 and not args.stop.exists():
        try:
            if gpu_is_idle(args):
                return True
        except subprocess.TimeoutExpired:
            print("GPU state query timed out; retrying the assigned GPU.", flush=True)
        time.sleep(5)
    return False


def main():
    parser = argparse.ArgumentParser()
    for field in ("root", "runtime", "model", "dataset", "cuda_toolkit", "cuda_compat"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--predecessor", type=Path, action="append", default=[])
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--compiler-bin", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--stage", choices=("primary", "larger-batches", "extended-window", "transfer"), default="primary")
    parser.add_argument("--after-exhaustion", type=Path)
    parser.add_argument("--after-previous-window", type=Path)
    parser.add_argument("--mistral-model", type=Path)
    parser.add_argument("--focus-512", action="store_true")
    parser.add_argument("--resume-registered", action="store_true")
    parser.add_argument("--completed-window", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.stage == "larger-batches") != bool(args.after_exhaustion):
        parser.error("the larger batch stage requires a completed primary schedule")
    if (args.stage in ("extended-window", "transfer")) != bool(args.after_previous_window):
        parser.error("the extended window requires the prior campaign registration")
    if (args.stage == "transfer") != bool(args.mistral_model):
        parser.error("the transfer window requires the Mistral model directory")
    if args.focus_512 and args.stage != "transfer":
        parser.error("--focus-512 applies to the natural-text transfer experiment")
    if args.resume_registered and not args.focus_512:
        parser.error("--resume-registered requires the pinned 512-request workload")
    if args.resume_registered and args.limit is not None:
        parser.error("--resume-registered keeps the full previous work order")
    if args.completed_window and not args.resume_registered:
        parser.error("--completed-window applies to a registered 512-request continuation")
    args.completed_window = [path.resolve() for path in args.completed_window]
    predecessor = args.after_exhaustion or args.after_previous_window
    if predecessor:
        args.predecessor = [predecessor, *reversed(args.completed_window), *args.predecessor]
    args.root = args.root.resolve()
    args.predecessor = list(dict.fromkeys(path.resolve() for path in args.predecessor))
    if args.root in args.predecessor:
        parser.error("the current run directory cannot be its own predecessor")
    args.cutoff_text = datetime.fromtimestamp(args.cutoff, timezone.utc).isoformat()
    args.root.mkdir(parents=True, exist_ok=True)
    args.stop = args.root / "paused"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["CUDA_HOME"] = str(args.cuda_toolkit)
    env["PATH"] = os.pathsep.join([str(args.cuda_toolkit / "bin"), str(args.runtime.parent),
                                  str(args.compiler_bin), env.get("PATH", "")])
    env["CC"] = str(args.compiler_bin / "x86_64-conda-linux-gnu-gcc")
    env["CXX"] = str(args.compiler_bin / "x86_64-conda-linux-gnu-g++")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(args.cuda_compat), env.get("LD_LIBRARY_PATH")]))
    env["TRITON_LIBCUDA_PATH"] = str(args.cuda_compat)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    rows = list(schedule(args.stage, args.focus_512))
    sources = {path.name: sha(path) for path in sorted(HERE.glob("*.py"))}
    registration = {
        "cutoff_utc": args.cutoff_text, "source": args.source, "files": sources,
        "device_sha256": hashlib.sha256(args.gpu.encode()).hexdigest(),
        "runtime": str(args.runtime), "cuda_toolkit": str(args.cuda_toolkit), "cuda_compat": str(args.cuda_compat),
    }
    if predecessor:
        prior_registration = predecessor / "registration.json"
        prior = json.loads(prior_registration.read_text())
        if prior["device_sha256"] != registration["device_sha256"]:
            raise RuntimeError("The original H100 assignment differs from the requested GPU.")
        if args.after_exhaustion and prior["cutoff_utc"] != args.cutoff_text:
            raise RuntimeError("The primary schedule uses a different cutoff.")
        if args.after_previous_window:
            prior_cutoff = datetime.fromisoformat(prior["cutoff_utc"]).timestamp()
            if prior_cutoff + 5 >= args.cutoff or any(
                prior["files"][name] != sources[name] for name in ("worker.py", "modern_patch.py")
            ):
                raise RuntimeError("The extended window needs a later cutoff and identical worker and candidate bytes.")
            if args.stage == "extended-window":
                rows = [(unit["seed"], unit["spec"]) for unit in prior["work"]] + rows
            if args.focus_512 and (prior.get("dataset_sha256") != DOLLY_SHA256 or any(
                prior["files"][name] != sources[name] for name in ("transfer_worker.py", "transfer_patch.py")
            )):
                raise RuntimeError("The 512-request repeat needs the same text, transfer worker, and candidate bytes.")
            if args.resume_registered:
                if prior.get("focused_concurrency") != 512:
                    raise RuntimeError("The prior window was not registered for the 512-request study.")
                rows = [(unit["seed"], unit["spec"]) for unit in prior["work"]]
                registration["resumed_registered_work"] = True
                child = prior
                completed_digests = []
                for path in reversed(args.completed_window):
                    ancestor = path / "registration.json"
                    digest = sha(ancestor)
                    earlier = json.loads(ancestor.read_text())
                    if (not child.get("resumed_registered_work")
                            or child.get("previous_registration_sha256") != digest
                            or earlier["device_sha256"] != registration["device_sha256"]
                            or earlier["work"] != prior["work"]):
                        raise RuntimeError("The completed window does not belong to this 512-request sequence.")
                    completed_digests.insert(0, digest)
                    child = earlier
                if child.get("resumed_registered_work"):
                    raise RuntimeError("Supply all completed windows back to the original 512-request registration.")
                if completed_digests:
                    registration["completed_registration_sha256"] = completed_digests
            registration["previous_cutoff_utc"] = prior["cutoff_utc"]
        registration["previous_registration_sha256"] = sha(prior_registration)
    rows = rows[:args.limit]
    specs = {(spec["name"], seed): spec for seed, spec in rows}
    if args.stage == "transfer":
        if sha(args.dataset) != DOLLY_SHA256:
            raise RuntimeError("The experiment requires the pinned Dolly file.")
        registration["dataset_sha256"] = DOLLY_SHA256
        if args.focus_512:
            registration["focused_concurrency"] = 512
    registration["work"] = [{"seed": seed, "spec": spec} for seed, spec in rows]
    registered = args.root / "registration.json"
    with ExitStack() as stack:
        coordinator_lock = stack.enter_context((args.root / "coordinator.lock").open("a+"))
        fcntl.flock(coordinator_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if registered.exists() and json.loads(registered.read_text()) != registration:
            raise RuntimeError("Registration differs from the existing experiment.")
        if not registered.exists():
            write(registered, registration)
        registration_hash = sha(registered)
        state = "waiting_for_previous_gpu_work"
        accepted = set()
        archived_rejections = set()
        write(args.root / "status.json", {"state": state, "utc": now(), "cutoff_utc": args.cutoff_text})
        try:
            if not acquire_previous(args, stack):
                state = "paused" if args.stop.exists() else "deadline_before_handoff"
                return
            if predecessor:
                previous_state = json.loads((predecessor / "status.json").read_text())["state"]
                allowed = ("schedule_exhausted", "schedule_finished_with_exclusions", "deadline") if (
                    args.after_previous_window) else ("schedule_exhausted",)
                if previous_state not in allowed or (predecessor / "paused").exists():
                    state = "primary_schedule_incomplete"
                    return
                if args.after_previous_window:
                    while time.time() < prior_cutoff + 5 and not args.stop.exists():
                        time.sleep(min(3, max(0, prior_cutoff + 5 - time.time())))
                    if args.stop.exists() or (predecessor / "paused").exists():
                        state = "paused"
                        return
                    if not gpu_is_idle(args):
                        raise RuntimeError("H100 is occupied after the predecessor window closed.")
                    accepted, archived_rejections, archived = verified_completed_pairs(
                        [*args.completed_window, predecessor])
                    write(args.root / "handoff.json", {"utc": now(), "previous_state": previous_state,
                          "previous_registration_sha256": registration["previous_registration_sha256"],
                          "previous_archive_sha256": sha(predecessor / "final-evidence.tar.gz"),
                          "completed_windows": archived,
                          "already_measured_pairs": len(accepted)})
            state = "schedule_exhausted"
            unavailable = set()
            rejected_workloads = previous_transfer_rejections(args.root, specs) if args.stage == "transfer" else set()
            if args.resume_registered:
                rejected_workloads.update(transfer_workload(specs[pair]) for pair in archived_rejections)
            if args.stage == "transfer":
                marker = args.mistral_model.parent / "download.complete"
                if not marker.exists() or marker.read_text().strip() != TRANSFER_MODELS[0][2]:
                    unavailable.add(TRANSFER_MODELS[0][1])
                    print("Pinned Mistral model unavailable at handoff; running the Qwen3 text controls.", flush=True)
            for seed, spec in rows:
                if args.stop.exists() or args.cutoff - time.time() < 90:
                    state = "paused" if args.stop.exists() else "deadline"
                    break
                if (spec["name"], seed) in accepted:
                    continue
                if spec.get("model_id") in unavailable:
                    continue
                workload_key = transfer_workload(spec)
                if workload_key in rejected_workloads:
                    continue
                dest = args.root / "units" / f'{spec["name"]}-s{seed}'
                dest.mkdir(parents=True, exist_ok=True)
                if (dest / "receipt.json").exists():
                    continue
                try:
                    result = run_pair(args, dest, spec, seed, registration_hash, env)
                except (OSError, RuntimeError, ValueError) as exc:
                    if args.stop.exists() or args.cutoff - time.time() < 90:
                        result = {"status": "partial_at_boundary", "reason": str(exc)}
                    else:
                        result = {"status": "worker_failure", "reason": str(exc)}
                write(dest / "receipt.json", {"case": spec["name"], "seed": seed, "utc": now(), **result})
                update_summary(args.root)
                print(spec["name"], seed, result["status"], result.get("gain_pct"), flush=True)
                if result["status"] == "partial_at_boundary":
                    state = "paused" if args.stop.exists() else "deadline"
                    break
                if args.stage == "transfer" and result["status"] in TRANSFER_REJECTIONS:
                    rejected_workloads.add(workload_key)
                    continue
                if result["status"] != "measured":
                    state = "requires_diagnosis"
                    break
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            state = "requires_diagnosis"
            write(args.root / "coordinator-error.json", {"utc": now(), "reason": str(exc)})
            raise
        finally:
            summary = update_summary(args.root)
            inherited = len(accepted & specs.keys())
            unfinished = len(specs) - inherited - sum(summary["counts"].values())
            if state == "schedule_exhausted" and (unfinished or summary["counts"].keys() - {"measured"}):
                state = "schedule_finished_with_exclusions"
            write(args.root / "status.json", {"state": state, "utc": now(), "cutoff_utc": args.cutoff_text,
                                             "counts": summary["counts"], "registered_pairs": len(specs),
                                             "inherited_pairs": inherited, "unclosed_pairs": unfinished})
            archive(args.root)


if __name__ == "__main__":
    main()
