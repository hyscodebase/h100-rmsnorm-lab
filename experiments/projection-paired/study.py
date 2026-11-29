"""Registered inputs and GPU entry point for paired projection measurements."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT / "experiments/rmsnorm-residual/vllm"
sys.path.insert(0, str(LIB))
import projection_chain_run as chain

PLAN = json.loads((HERE / "plan.json").read_bytes())
ID = PLAN["study_id"]
END = datetime.fromisoformat(PLAN["window_end_utc"]).timestamp()
BEGIN = datetime.fromisoformat(PLAN["window_start_utc"]).timestamp()
WIDTHS = tuple(PLAN["widths"])
SEEDS = tuple(PLAN["timing_seeds"])
QUAL = PLAN["qualification_seed"]
HISTORY = {int(k): v for k, v in PLAN["historical"].items()}
FRESH_SOURCES = (
    *chain.SOURCES,
    *(str((HERE / name).relative_to(ROOT)) for name in ("study.py", "plan.json", "PLAN.md")),
)


@dataclass(frozen=True)
class Job:
    kind: str
    width: int
    seed: int

    @property
    def key(self):
        return f"{self.kind}-w{self.width}-s{self.seed}"

    @property
    def is_historical(self):
        return self.kind in ("historical-q", "historical")

    @property
    def is_timing(self):
        return self.kind in ("historical", "paired")

    @property
    def limit(self):
        return PLAN["remote_limit_seconds"].get(self.kind, PLAN["remote_limit_seconds"]["qualify"])

    @property
    def qualification(self):
        if self.is_historical:
            return Job("historical-q", self.width, HISTORY[self.width]["qualification"])
        return Job("qualify", self.width, QUAL)


def ordered_jobs():
    old_widths = tuple(HISTORY)
    for width in old_widths:
        yield Job("historical-q", width, HISTORY[width]["qualification"])
    for index in range(3):
        for offset in range(len(old_widths)):
            width = old_widths[(index + offset) % len(old_widths)]
            yield Job("historical", width, HISTORY[width]["seeds"][index])
    for width in WIDTHS:
        yield Job("qualify", width, QUAL)
    for index, seed in enumerate(SEEDS):
        for offset in PLAN["balanced_width_offsets"]:
            yield Job("paired", WIDTHS[(offset + index) % len(WIDTHS)], seed)


def historical_path(job):
    return LIB / (HISTORY[job.width]["archive"] + "-results") / f"s{job.seed}.json"


def workload(job):
    if job.is_historical:
        return chain.WORKLOADS[job.width]
    return chain.Workload(job.width, QUAL, SEEDS, FRESH_SOURCES, PLAN["paired_period_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--downstream-width", type=int, required=True, choices=WIDTHS)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--qualified", type=Path)
    args = parser.parse_args()
    revision = os.environ.get("BENCH_REVISION", "")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        parser.error("Provide the registered source revision.")
    kind = "qualify" if args.seed == QUAL else "paired"
    job = Job(kind, args.downstream_width, args.seed)
    if job not in ordered_jobs():
        parser.error("Unregistered job.")
    qualification = json.loads(args.qualified.read_bytes()) if args.qualified else None
    result = chain.checkpoint(job.seed, args.asset_dir, qualification, revision, workload=workload(job))
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
