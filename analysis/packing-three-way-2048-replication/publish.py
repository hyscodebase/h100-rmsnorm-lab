"""Copy accepted coordinator receipts and raw GPU artifacts into Git results."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/packing-three-way-2048-replication"))
import campaign
import design


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_publishable(path):
    return path.is_file() and path.suffix != ".pyc" and "__pycache__" not in path.parts


def copy_file(source, target):
    source, target = Path(source), Path(target)
    if source.is_symlink() or not source.is_file() or target.exists() or target.is_symlink():
        raise ValueError("Refusing missing, unsafe, or replacement publication file: " + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if target.read_bytes() != source.read_bytes():
        raise ValueError("Published byte copy differs: " + str(source))


def accepted_attempts(plan, config, config_hash, stage):
    state, results = campaign.stage_paths(config, stage)
    binding, _, _ = campaign.build_binding(ROOT, plan, config, config_hash, stage)
    binding_path = state / "binding.json"
    if binding_path.is_symlink() or not binding_path.is_file():
        raise ValueError("Frozen campaign binding is missing or unsafe")
    if json.loads(binding_path.read_bytes()) != binding:
        raise ValueError("Current source/config/input binding differs from the executed campaign")
    campaign.read_completed(plan, config, stage, binding)
    attempts = state / "attempts"
    if not attempts.is_dir():
        raise ValueError("No closed coordinator attempt directory exists")
    accepted = {}
    for attempt in sorted(attempts.iterdir()):
        if attempt.is_symlink() or not attempt.is_dir():
            raise ValueError("Unsafe attempt directory")
        receipt_path = attempt / "receipt.json"
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise ValueError("Attempt is missing its receipt")
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get("phase") == "started":
            raise ValueError("An uncertain attempt must be reviewed before publication")
        if receipt.get("phase") != "accepted":
            continue
        identity = campaign.key(receipt["mode"], receipt["pool"], receipt["seed"])
        if identity in accepted:
            raise ValueError("Duplicate accepted attempt for " + identity)
        accepted[identity] = (attempt, receipt)
    return accepted, binding


def publish(stage, config_path):
    plan = design.load()
    design.require_executable(plan)
    config, config_hash = campaign.load_config(config_path, ROOT)
    accepted, binding = accepted_attempts(plan, config, config_hash, stage)
    if stage == "pilot" and set(accepted) != {"pilot-s9700"}:
        raise ValueError("Pilot publication requires its single closed seed-9700 unit")
    if stage == "timing":
        expected = {campaign.key(mode, pool, seed) for mode, pool, seed in campaign.jobs(plan, "timing")}
        if set(accepted) != expected:
            raise ValueError("Timing publication requires every exact registered seed/pool unit")
    if stage == "pilot":
        destination = ROOT / "results/packing-three-way-2048-replication/pilot"
        if destination.exists():
            raise ValueError("Pilot results already exist; preserve the published dataset")
        destination.mkdir(parents=True)
        attempt, receipt = accepted["pilot-s9700"]
        record = attempt / "downloaded/record.json"
        canonical_record = Path(config["local"]["results_dir"]) / "pilot/records/pilot-s9700.json"
        if not record.is_file() or record.read_bytes() != canonical_record.read_bytes():
            raise ValueError("Accepted pilot record differs from its downloaded transport")
        copy_file(record, destination / "record.json")
        copy_file(attempt / "downloaded/transport.json", destination / "transport.json")
        copy_file(attempt / "downloaded/cli.stdout", destination / "cli.stdout")
        copy_file(attempt / "downloaded/cli.stderr", destination / "cli.stderr")
        copy_file(Path(config["local"]["state_dir"]) / "pilot/binding.json",
                  destination / "coordinator/campaign-binding.json")
        for item in ("receipt.json", "request.json", "ssh.json", "ssh.stderr"):
            copy_file(attempt / item, destination / "coordinator" / item)
        archive = attempt / "ssh.stdout.tar.gz.partial"
        copy_file(archive, destination / "coordinator/transport.tar.gz")
        artifact_dir = attempt / "downloaded/record-artifacts"
        if artifact_dir.exists():
            for item in sorted(artifact_dir.iterdir()):
                copy_file(item, destination / "record-artifacts" / item.name)
    else:
        destination = ROOT / "results/packing-three-way-2048-replication/timing"
        records = destination / "records"
        if destination.exists():
            raise ValueError("Timing results already exist; preserve the published dataset")
        records.mkdir(parents=True)
        for identity, (attempt, receipt) in sorted(accepted.items()):
            record = attempt / "downloaded/record.json"
            canonical_record = Path(config["local"]["results_dir"]) / "timing/records" / (identity + ".json")
            if not record.is_file() or record.read_bytes() != canonical_record.read_bytes():
                raise ValueError("Accepted timing record differs from downloaded transport: " + identity)
            copy_file(record, records / (identity + ".json"))
            unit_dir = destination / "units" / identity
            for item in ("transport.json", "cli.stdout", "cli.stderr"):
                copy_file(attempt / "downloaded" / item, unit_dir / item)
            for item in ("receipt.json", "request.json", "ssh.json", "ssh.stderr"):
                copy_file(attempt / item, unit_dir / "coordinator" / item)
            copy_file(Path(config["local"]["state_dir"]) / "timing/binding.json",
                      unit_dir / "coordinator/campaign-binding.json")
            copy_file(attempt / "ssh.stdout.tar.gz.partial", unit_dir / "coordinator/transport.tar.gz")
            artifact_dir = attempt / "downloaded/record-artifacts"
            if artifact_dir.exists():
                for item in sorted(artifact_dir.iterdir()):
                    copy_file(item, records / "artifacts" / identity / item.name)
    inventory = []
    for item in sorted(destination.rglob("*")):
        if is_publishable(item) and item.name != "SHA256SUMS":
            inventory.append((item.relative_to(destination).as_posix(), sha(item.read_bytes())))
    (destination / "SHA256SUMS").write_text("".join(digest + "  " + name + "\n" for name, digest in inventory))
    return dict(stage=stage, published_units=len(accepted), path=str(destination), files=len(inventory),
                sha256_manifest=str(destination / "SHA256SUMS"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "timing"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(publish(args.stage, args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
