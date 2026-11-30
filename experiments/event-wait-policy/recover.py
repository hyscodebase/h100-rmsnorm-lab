"""Recover a completed GPU record rejected by the corrected local validator."""
import argparse
import json
from pathlib import Path
import subprocess
import uuid

import campaign as c

r = c.original
SCRIPT = Path(__file__).resolve()
SCRIPT_NAME = str(SCRIPT.relative_to(c.ROOT))
VALIDATOR_NAME = "experiments/event-wait-policy/campaign.py"


def evidence_path(name, folder):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Recovery evidence path must be repository-relative")
    path = (c.ROOT / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Recovery evidence lies outside its archive")
    return path


def source_attempt(record, path):
    attempt = r.read(path)
    if (path.name != record["key"] + "-" + record["attempt"] + ".json"
            or attempt.get("key") != record["key"]
            or attempt.get("attempt") != record["attempt"]
            or attempt.get("producing_attempt") != record["attempt"]
            or attempt.get("status") != "rejected" or attempt.get("cache_only")
            or attempt.get("transport_exit") != 0):
        raise ValueError("Original receipt does not document this locally rejected GPU result")
    return attempt


def validate_recovery_receipt(entry, record, accepted_bytes):
    if (entry.get("origin") != "local_validation_recovery" or entry.get("cache_only") is not True
            or entry.get("status") != "closed" or entry.get("key") != record["key"]
            or entry.get("producing_attempt") != record["attempt"]
            or entry.get("attempt") == record["attempt"]
            or entry.get("record_sha256") != r.ev.sha(accepted_bytes)
            or entry.get("transport_exit") is not None):
        raise ValueError("Invalid local validation-recovery receipt")
    proof = entry["local_recovery"]
    rejected = evidence_path(proof["rejected_record_path"], r.RAW / "rejected")
    producer = evidence_path(proof["rejected_attempt_path"], r.RAW / "attempts")
    source_bytes = rejected.read_bytes()
    source = json.loads(source_bytes)
    if (rejected.name != record["key"] + "-" + record["attempt"] + ".json"
            or r.ev.sha(source_bytes) != proof["rejected_record_sha256"]
            or r.ev.sha(producer.read_bytes()) != proof["rejected_attempt_sha256"]
            or source != record or accepted_bytes != r.ev.canonical(source) + b"\n"):
        raise ValueError("Recovered bytes differ from their preserved rejected source")
    source_attempt(record, producer)
    revision = proof["validator_campaign_revision"]
    controls = {name: r.ev.sha(r.ev.blob(revision, name)) for name in c.CONTROL_NAMES}
    if (proof["validator_controller_manifest_sha256"] != r.ev.sha(r.ev.canonical(controls))
            or proof["validator_source_sha256"] != controls[VALIDATOR_NAME]):
        raise ValueError("Recovery validator provenance differs from its Git source")
    script_name = proof["recovery_script_path"]
    if script_name != SCRIPT_NAME:
        raise ValueError("Unexpected recovery entry point")
    script_revision = proof.get("recovery_script_revision")
    script_bytes = r.ev.blob(script_revision, script_name) if script_revision else SCRIPT.read_bytes()
    if r.ev.sha(script_bytes) != proof["recovery_script_sha256"]:
        raise ValueError("Recovery entry-point source differs")


def script_revision():
    revision = r.io_utils.git("rev-parse", "HEAD")
    result = subprocess.run(
        ["git", "show", revision + ":" + SCRIPT_NAME], cwd=c.ROOT,
        capture_output=True, check=False,
    )
    return revision if result.returncode == 0 and result.stdout == SCRIPT.read_bytes() else None


def recover(path):
    path = path.resolve()
    if not path.is_relative_to((r.RAW / "rejected").resolve()):
        raise ValueError("Select an archived rejected record")
    c.STATE.mkdir(parents=True, exist_ok=True)
    with r.io_utils.lab.worker_lock(c.STATE):
        rejected_bytes = path.read_bytes()
        record = json.loads(rejected_bytes)
        matches = [job for job in c.jobs() if c.key(*job) == record["key"]]
        if len(matches) != 1:
            raise ValueError("Rejected checkpoint is outside the registered queue")
        policy, rows, width, seed = matches[0]
        c.select_mode(policy)
        if (record.get("status") != "measured" or record.get("exit_code") != 0
                or not record.get("result", {}).get("gate_passed")
                or path.name != record["key"] + "-" + record["attempt"] + ".json"):
            raise ValueError("Recovery requires a complete successful GPU result")
        producer_path = r.RAW / "attempts" / path.name
        source_attempt(record, producer_path)
        qualification = r.qualification_bytes(rows, width, seed)
        c.validate(rows, width, seed, record, qualification)
        data = r.ev.canonical(record) + b"\n"
        destination = r.RAW / "records" / (record["key"] + ".json")
        closed = []
        for candidate in (r.RAW / "attempts").glob(record["key"] + "-*.json"):
            item = r.read(candidate)
            if (item.get("status") == "closed" and item.get("producing_attempt") == record["attempt"]
                    and item.get("record_sha256") == r.ev.sha(data)):
                closed.append((candidate, item))
        if len(closed) > 1:
            raise ValueError("Multiple closing receipts require reconciliation")
        if destination.exists():
            if destination.read_bytes() != data or len(closed) != 1:
                raise ValueError("Existing accepted evidence differs or lacks its unique closing receipt")
            if closed[0][1].get("origin") == "local_validation_recovery":
                validate_recovery_receipt(closed[0][1], record, data)
            print("Already accepted", record["key"], flush=True)
            return destination
        if closed:
            receipt_path, entry = closed[0]
            validate_recovery_receipt(entry, record, data)
        else:
            revision, controls, _, _, _ = c.campaign_sources()
            token = uuid.uuid4().hex
            receipt_path = r.RAW / "attempts" / (record["key"] + "-" + token + ".json")
            now = r.io_utils.now()
            entry = dict(
                key=record["key"], attempt=token, producing_attempt=record["attempt"],
                started_utc=now, finished_utc=now, status="closed", cache_only=True,
                origin="local_validation_recovery", record_sha256=r.ev.sha(data),
                local_recovery=dict(
                    recovery_type="corrected_local_validator",
                    rejected_record_path=str(path.relative_to(c.ROOT)),
                    rejected_record_sha256=r.ev.sha(rejected_bytes),
                    rejected_attempt_path=str(producer_path.relative_to(c.ROOT)),
                    rejected_attempt_sha256=r.ev.sha(producer_path.read_bytes()),
                    validator_campaign_revision=revision,
                    validator_controller_manifest_sha256=r.ev.sha(r.ev.canonical(controls)),
                    validator_source_sha256=controls[VALIDATOR_NAME],
                    recovery_script_path=SCRIPT_NAME,
                    recovery_script_revision=script_revision(),
                    recovery_script_sha256=r.ev.sha(SCRIPT.read_bytes()),
                ),
            )
            validate_recovery_receipt(entry, record, data)
            # A saved close can finish a retry if the process exits before the record write.
            r.io_utils.put(receipt_path, entry)
        r.io_utils.atomic(destination, data)
        if path.read_bytes() != rejected_bytes:
            raise ValueError("Preserved rejected evidence changed during recovery")
        print("Recovered without GPU execution", record["key"], flush=True)
        return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rejected", type=Path, required=True)
    args = parser.parse_args()
    recover(args.rejected)
