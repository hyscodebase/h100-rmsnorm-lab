"""Derive a reviewable activation plan; no GPU, network, publication or commit actions."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import factorial_contract as contract

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPORTS = ("summary.json", "primary.csv", "source-pin.json")


def revision(value):
    if re.fullmatch("[a-f0-9]{40}", value) is None:
        raise argparse.ArgumentTypeError("reviewed commit must be 40 lowercase hexadecimal characters")
    return value


def verify_prior_report(root):
    completed = subprocess.run(
        [sys.executable, str(root / "experiments/replay-strategy/report.py"), "--verify"],
        cwd=root, capture_output=True, text=True, timeout=120)
    if completed.returncode:
        message = completed.stderr.strip().splitlines()
        raise ValueError("Prior report verification failed: " + (message[-1] if message else "nonzero exit"))


def reviewed_exports(root, commit):
    payloads = []
    for name in EXPORTS:
        relative = "results/replay-strategy/" + name
        current = (root / relative).read_bytes()
        recorded = subprocess.check_output(["git", "show", commit + ":" + relative], cwd=root, stderr=subprocess.PIPE)
        if current != recorded:
            raise ValueError("Current prior export differs from reviewed commit: " + name)
        payloads.append(current)
    return payloads


def derive_plan(current, commit, payloads, start_utc):
    """Generate only an in-memory copy, then validate the complete evidence."""
    revision(commit)
    plan = copy.deepcopy(current)
    summary = json.loads(payloads[0])
    if summary.get("timing_units") != 18 or summary.get("qualification_units") != 6:
        raise ValueError("Prior replay matrix is incomplete: "
            + str(summary.get("timing_units")) + "/18 timings and "
            + str(summary.get("qualification_units")) + "/6 qualifications")
    primary = list(csv.DictReader(io.StringIO(payloads[1].decode("utf-8"))))
    selected = {}
    for rows, width in contract.PRIOR_SHAPES:
        for candidate in ("r8", "r1"):
            group = [item for item in primary if (int(item["rows"]), int(item["width"]), item["candidate_strategy"])
                     == (rows, width, candidate)]
            if len(group) == 6 and all(item["complete_strategy_pair"] == "True" and item["evaluable"] == "True"
                    and float(item["cpu_per_row_ratio"]) <= .50
                    and float(item["wall_rate_ratio"]) >= .99
                    and float(item["cuda_rate_ratio"]) >= .99 for item in group):
                selected[f"r{rows}-w{width}"] = int(candidate[1:])
                break
    plan["shapes"] = [list(shape) for shape in contract.PRIOR_SHAPES if f"r{shape[0]}-w{shape[1]}" in selected]
    plan["selection"].update(state="final", reviewed_source_revision=commit,
        reviewed_summary_sha256=hashlib.sha256(payloads[0]).hexdigest(),
        reviewed_primary_sha256=hashlib.sha256(payloads[1]).hexdigest(), selected_replays=selected)
    plan.update(registered=True, start_utc=start_utc)
    plan["primary"] = [[arm, *shape, seed] for index, seed in enumerate(plan["timing_seeds"])
                       for arm in plan["williams_rows"][index] for shape in plan["shapes"]]
    plan["optional"] = []
    contract.require_registered(plan)
    contract.verify_selection_evidence(plan, *payloads)
    contract.verify_queue(plan)
    return plan if selected else None


def atomic_plan(path, data):
    """Replace only plan.json; temporary output stays in its own directory."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".selection-", delete=False) as output:
            temporary = Path(output.name)
            os.fchmod(output.fileno(), path.stat().st_mode & 0o777)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-commit", required=True, type=revision)
    parser.add_argument("--apply", action="store_true", help="atomically write the validated copy to plan.json")
    args = parser.parse_args(argv)
    try:
        verify_prior_report(ROOT)  # Separate interpreter: never import the prior campaign here.
        payloads = reviewed_exports(ROOT, args.reviewed_commit)
        path = ROOT / "experiments/wait-replay-factorial/plan.json"
        current = json.loads(path.read_bytes())
        plan = derive_plan(current, args.reviewed_commit, payloads, datetime.now(timezone.utc).isoformat())
        if plan is None:
            print("No candidate passes the complete registered replay screen; no activation. Live plan unchanged.")
            return 0
        data = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
        if args.apply:
            atomic_plan(path, data)
            print("Validated selection written atomically to plan.json. No GPU work started.")
        else:
            sys.stdout.write(data.decode())
            print("Dry run: live plan.json unchanged. Review this copy before --apply.", file=sys.stderr)
        return 0
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print("Selection finalization refused: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
