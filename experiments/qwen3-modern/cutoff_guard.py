"""Close only this campaign's lingering worker groups at its GPU deadline."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def process_groups(worker_paths, state):
    groups, workers = set(), set()
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            if stat_path.stat().st_uid != os.getuid():
                continue
            pid = int(stat_path.parent.name)
            stat = stat_path.read_text().rsplit(")", 1)[1].split()
            group, session = int(stat[2]), int(stat[3])
            if group != session or stat[0] == "Z":
                continue
            groups.add(group)
            if pid != group:
                continue
            argv = os.fsdecode(stat_path.with_name("cmdline").read_bytes()).split("\0")
            if worker_paths.intersection(argv) and "--result" in argv:
                result = Path(argv[argv.index("--result") + 1])
                if result.is_relative_to(state / "units"):
                    workers.add(group)
        except (OSError, ValueError, IndexError):
            continue
    return groups, workers


def gpu_sample(gpu):
    helper = Path(__file__).with_name("gpu_state.py")
    if helper.exists():
        try:
            result = subprocess.run([sys.executable, "-B", str(helper), gpu], capture_output=True,
                                    text=True, timeout=24, check=True)
            return {**json.loads(result.stdout), "returncode": result.returncode}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return {"error": str(error)}
    command = ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        return {"returncode": result.returncode, "processes": result.stdout.splitlines(), "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True, action="append",
                        help="Worker executable script to guard. Repeat for each worker type.")
    parser.add_argument("--stay-armed", action="store_true",
                        help="Keep guarding this state directory through coordinator restarts.")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    args = parser.parse_args()
    state = args.state.resolve(strict=True)
    worker_paths = {str(path.resolve(strict=True)) for path in args.worker}
    receipt = state / "cutoff-guard.json"
    write(receipt, {"state": "armed", "cutoff": datetime.fromtimestamp(args.cutoff, timezone.utc).isoformat()})
    known = set()
    while time.time() < args.cutoff - 2:
        try:
            status = json.loads((state / "status.json").read_text())["state"]
        except FileNotFoundError:
            status = "waiting_for_previous_gpu_work"
        if not args.stay_armed and status not in ("running", "waiting_for_previous_gpu_work"):
            write(receipt, {"state": "campaign_closed_before_cutoff", "campaign_state": status,
                            "gpu": gpu_sample(args.gpu)})
            return
        remaining = args.cutoff - time.time()
        if remaining <= 90:
            groups, workers = process_groups(worker_paths, state)
            known = (known & groups) | workers
        time.sleep(min(1 if remaining <= 90 else 30, max(0, remaining - 2)))
    groups, workers = process_groups(worker_paths, state)
    killed = []
    for group in sorted((known & groups) | workers):
        try:
            os.killpg(group, signal.SIGKILL)
            killed.append(group)
        except ProcessLookupError:
            continue
    time.sleep(max(0, args.cutoff - time.time()))
    write(receipt, {"state": "cutoff_verified", "killed_worker_groups": killed,
                    "observed_utc": datetime.now(timezone.utc).isoformat(), "gpu": gpu_sample(args.gpu)})


if __name__ == "__main__":
    main()
