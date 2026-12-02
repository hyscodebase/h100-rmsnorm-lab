"""Derive the single held-out work count from the published fresh pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/packing-three-way-2048-replication"))
import design
import preparation
import protocol


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True, timeout=30).stdout.strip()


def git_bytes(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, timeout=30).stdout


def publication(revision, relative, expected):
    raw = git_bytes("cat-file", "blob", revision + ":" + relative)
    if raw != expected:
        raise ValueError("Published pilot bytes differ from the closed record")


def create(record_path=None, output_path=None):
    if git("branch", "--show-current") != "main":
        raise ValueError("Timing pin must be generated from main")
    plan = design.load()
    design.require_executable(plan)
    registration = plan["registration"]
    relative = registration["pilot_record_path"]
    controlled = ("experiments/packing-three-way-2048-replication/design.json",
                  registration["three_way_source_pin"]["path"], relative,
                  "analysis/packing-three-way-2048-replication/pin_timing.py")
    if git("status", "--porcelain", "--", *controlled):
        raise ValueError("Timing-pin source, plan, or published pilot has local changes")
    head = git("rev-parse", "HEAD")
    if "origin/main" not in git("branch", "-r", "--contains", head).splitlines():
        raise ValueError("Timing-pin inputs must already be on origin/main")
    record_path = Path(record_path or ROOT / relative).resolve(strict=True)
    if record_path != (ROOT / relative).resolve() or record_path.is_symlink():
        raise ValueError("Timing pin must read the registered published pilot path")
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    source_pin_bytes = (ROOT / registration["three_way_source_pin"]["path"]).read_bytes()
    if sha(source_pin_bytes) != registration["three_way_source_pin"]["sha256"]:
        raise ValueError("Registered three-way source pin changed")
    if (record.get("study_id") != plan["study_id"] or record.get("mode") != "pilot"
            or record.get("seed") != plan["pilot"]["seed"] or record.get("status") != "qualified"
            or record.get("gate_passed") is not True or record.get("supervisor_closed") is not True
            or record.get("supervisor_returncode") != 0
            or record.get("plan_sha256") != sha(canonical(plan))
            or record.get("source_pin_sha256") != registration["three_way_source_pin"]["sha256"]
            or len(record.get("pilot_conditions", [])) != 9):
        raise ValueError("Pilot must be a closed positive nine-condition run for this exact plan")
    conditions = []
    for row in record["pilot_conditions"]:
        samples = row.get("samples")
        if len(samples) != 5:
            raise ValueError("Every pilot condition must retain exactly five R8 samples")
        conditions.append(dict(backend=row.get("backend"), pool=row.get("pool"),
                               cuda_seconds=[sample.get("cuda_event_seconds") for sample in samples],
                               wall_seconds=[sample.get("wall_seconds") for sample in samples]))
    calibration = protocol.derive_pilot_work(conditions)
    revision = git("log", "-1", "--format=%H", "--", relative)
    if "origin/main" not in git("branch", "-r", "--contains", revision).splitlines():
        raise ValueError("Pilot record must already be published on origin/main")
    publication(revision, relative, record_bytes)
    timing = {
        "schema_version": 1,
        "study_id": plan["study_id"],
        "plan_sha256": sha(canonical(plan)),
        "source_pin_sha256": registration["three_way_source_pin"]["sha256"],
        "pilot_record_sha256": sha(record_bytes),
        "pilot_publication_revision": revision,
        "timing_controller_sha256": sha((ROOT / "analysis/packing-three-way-2048-replication/pin_timing.py").read_bytes()),
        "replay_bursts_per_period": calibration["burst_count"],
        "projected_max_wall_seconds": calibration["projected_max_wall_seconds"],
        "condition_medians": calibration["condition_medians"],
    }
    raw = canonical(timing) + b"\n"
    output_path = Path(output_path or ROOT / registration["timing_pin_path"])
    if output_path.resolve() != (ROOT / registration["timing_pin_path"]).resolve():
        raise ValueError("TIMING_PIN output must use its registered repository path")
    if output_path.exists():
        raise ValueError("TIMING_PIN already exists; do not replace a frozen work count")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw)
    return dict(status="timing-pin-prepared", pilot_publication_revision=revision,
                pilot_record_sha256=sha(record_bytes), replay_bursts_per_period=calibration["burst_count"],
                projected_max_wall_seconds=calibration["projected_max_wall_seconds"],
                timing_pin_sha256=sha(raw), next_step="publish TIMING_PIN.json before any held-out unit")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-record", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(create(args.pilot_record, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
