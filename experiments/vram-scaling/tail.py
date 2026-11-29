"""Run the three missing seed-4210 cells under a separately dated budget."""
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/projection-paired"))
import collect
import evidence
import study

START = datetime.fromisoformat("2026-11-29T10:37:49+00:00").timestamp()
END = datetime.fromisoformat("2026-11-29T12:37:49+00:00").timestamp()
OUT = ROOT / "results/vram-scaling"
STATE = ROOT / ".lab/vram-scaling"
TAIL = (12288, 5120, 4096)
SEED = 4210


def main():
    revision = evidence.checked_pin()
    historic = evidence.RECORDS
    archive = OUT / "continuation"
    collect.STATE = STATE
    collect.MARKER = STATE / "paused"
    evidence.OUT = archive
    evidence.RECORDS = archive / "raw/records"
    evidence.ATTEMPTS = archive / "raw/attempts"
    # verify_job and transport use the new clock only inside this process.
    # The source manifest, qualifications and previously closed archive stay pinned.
    study.BEGIN, study.END = START, END
    sample = json.loads((historic / "paired-w8192-s4210.json").read_bytes())["result"]
    common = evidence.common_fingerprints(sample)
    STATE.mkdir(parents=True, exist_ok=True)
    with collect.lab.worker_lock(STATE):
        for width in TAIL:
            job = study.Job("paired", width, SEED)
            q = json.loads((historic / (job.qualification.key + ".json")).read_bytes())
            path = evidence.RECORDS / (job.key + ".json")
            if not path.exists():
                if not collect.run_one(job, revision, {job.qualification: q}):
                    return
            record = json.loads(path.read_bytes())
            evidence.verify_job(job, record, revision, q["result"])
            if evidence.common_fingerprints(record["result"]) != common:
                raise ValueError("Seed 4210 upstream inputs differ across sessions")
            receipts = [json.loads(p.read_bytes()) for p in evidence.ATTEMPTS.glob(job.key+"-*.json")]
            if sum(a.get("raw_sha256") == evidence.sha(path.read_bytes()) and
                   a.get("producing_attempt_id") == record["producing_attempt_id"] and
                   a.get("outcome") in ("saved", "recovered") for a in receipts) != 1:
                raise ValueError("Missing unique receipt for the continuation")
            print("Accepted", job.key, flush=True)


if __name__ == "__main__":
    main()
