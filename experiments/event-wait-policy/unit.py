"""Compare requested end-event wait flags with identical host-stage instrumentation."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = json.loads((HERE / "plan.json").read_bytes())
TEMPLATE = ROOT / PLAN["instrumentation_path"]
spec = importlib.util.spec_from_file_location("event_wait_instrumentation", TEMPLATE)
diagnostic = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = diagnostic
spec.loader.exec_module(diagnostic)
d = diagnostic.d
d.QUAL = PLAN["qualification_seed"]
d.SEEDS = tuple(PLAN["timing_seeds"])
ORIGINAL_INIT = d.chain.base.Replay.__init__
END_EVENT_REQUESTS = []


def configure_policy(policy):
    if policy not in PLAN["modes"]:
        raise ValueError("Unregistered event-wait policy")

    def initialize(self, torch, works):
        ORIGINAL_INIT(self, torch, works)
        request = dict(enable_timing=True, blocking=policy == "blocking", interprocess=False)
        self.end = torch.cuda.Event(**request)
        END_EVENT_REQUESTS.append(request)

    d.chain.base.Replay.__init__ = initialize
    d.chain.base.Replay.burst = diagnostic.instrumented_burst
    d.chain.base.collect_window = diagnostic.instrumented_window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--width", type=int, choices=d.WIDTHS, required=True)
    ap.add_argument("--seed", type=int, choices=(d.QUAL, *d.SEEDS), required=True)
    ap.add_argument("--assets", type=Path, required=True)
    args = ap.parse_args()
    policy = os.environ["EVENT_WAIT_POLICY"]
    configure_policy(policy)
    import torch
    qualification = None if args.seed == d.QUAL else json.loads(Path("qualified.json").read_bytes())
    if qualification is not None and qualification["event_wait"]["policy"] != policy:
        raise ValueError("Qualification belongs to another requested wait policy")
    observer = None
    if args.seed == d.QUAL:
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        observer = diagnostic.Observer(uuid, time.perf_counter())
    try:
        with d.row_count(args.rows):
            record = d.chain.checkpoint(args.seed, args.assets, qualification,
                                       os.environ["BENCH_REVISION"], workload=d.workload(args.width))
    finally:
        if observer is not None:
            calibration = observer.finish()
    if observer is not None:
        record["qualification_nvml"] = calibration
    if not END_EVENT_REQUESTS:
        raise ValueError("No requested end-event constructor was recorded")
    record["diagnostics"] = dict(mode="instrumented", windows=diagnostic.WINDOWS)
    record["event_wait"] = dict(policy=policy, end_event_requests=END_EVENT_REQUESTS)
    print(json.dumps(record, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
