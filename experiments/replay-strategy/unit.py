"""Compare replay grouping with blocking timed end events and fixed GPU graphs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import replay_contract as contract

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = json.loads((HERE / "plan.json").read_bytes())
spec = importlib.util.spec_from_file_location(
    "replay_strategy_instrumentation", ROOT / PLAN["instrumentation_path"])
diagnostic = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = diagnostic
spec.loader.exec_module(diagnostic)
d = diagnostic.d
d.QUAL = PLAN["qualification_seed"]
d.SEEDS = tuple(PLAN["timing_seeds"])
ORIGINAL_INIT = d.chain.base.Replay.__init__
ORIGINAL_VERIFY_OUTPUTS = d.chain.verify_outputs
END_EVENT_REQUESTS = []
QUALIFICATION_REPLAY_CHECKS = []
SELECTED_REPLAYS = None


def configure_replay():
    def initialize(self, torch, works):
        ORIGINAL_INIT(self, torch, works)
        request = dict(enable_timing=True, blocking=True, interprocess=False)
        self.end = torch.cuda.Event(**request)
        END_EVENT_REQUESTS.append(request)

    d.chain.base.Replay.__init__ = initialize
    d.chain.base.Replay.burst = diagnostic.instrumented_burst
    d.chain.base.collect_window = diagnostic.instrumented_window


def qualification_outputs(torch, runner, graphs, works, norm_weight, weights):
    backends = {id(graph): name for name, graph in graphs.items()}
    original_burst = diagnostic.ORIGINAL_BURST

    def selected_burst(self, graph, requested):
        if requested != 1 or id(graph) not in backends:
            raise ValueError("Unexpected qualification replay call")
        milliseconds = original_burst(self, graph, SELECTED_REPLAYS)
        QUALIFICATION_REPLAY_CHECKS.append({
            "backend": backends[id(graph)],
            "requested_replays": requested,
            "executed_replays": SELECTED_REPLAYS,
            "streams": len(self.streams),
            "normalized_rows": len(self.streams) * SELECTED_REPLAYS * d.chain.run.OPS * d.chain.ROWS,
            "cuda_ms": milliseconds,
        })
        return milliseconds

    diagnostic.ORIGINAL_BURST = selected_burst
    try:
        return ORIGINAL_VERIFY_OUTPUTS(torch, runner, graphs, works, norm_weight, weights)
    finally:
        diagnostic.ORIGINAL_BURST = original_burst


def main():
    global SELECTED_REPLAYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--width", type=int, choices=d.WIDTHS, required=True)
    ap.add_argument("--seed", type=int, choices=(d.QUAL, *d.SEEDS), required=True)
    ap.add_argument("--assets", type=Path, required=True)
    args = ap.parse_args()
    mode = os.environ["REPLAY_STRATEGY"]
    SELECTED_REPLAYS = PLAN["replay_counts"][mode]
    configure_replay()
    if args.seed == d.QUAL:
        d.chain.verify_outputs = qualification_outputs
    import torch
    qualification = None if args.seed == d.QUAL else json.loads(Path("qualified.json").read_bytes())
    expected = contract.work(args.rows, SELECTED_REPLAYS, d.chain.base.STREAMS, d.chain.run.OPS)
    if qualification is not None and qualification["replay_contract"] != expected:
        raise ValueError("Qualification belongs to another replay strategy")
    observer = None
    if args.seed == d.QUAL:
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        observer = diagnostic.Observer(uuid, time.perf_counter())
    try:
        with contract.replay_count(SELECTED_REPLAYS, d.chain.base), d.row_count(args.rows):
            record = d.chain.checkpoint(args.seed, args.assets, qualification,
                                       os.environ["BENCH_REVISION"], workload=d.workload(args.width))
    finally:
        if observer is not None:
            calibration = observer.finish()
    if observer is not None:
        record["qualification_nvml"] = calibration
    if not END_EVENT_REQUESTS:
        raise ValueError("No blocking end-event constructor was recorded")
    for probe in QUALIFICATION_REPLAY_CHECKS:
        checks = record["numerical"]["graph_checks"][probe["backend"]]
        serialized = json.dumps(checks, sort_keys=True, separators=(",", ":")).encode()
        probe["post_graph_checks_sha256"] = hashlib.sha256(serialized).hexdigest()
    record["diagnostics"] = dict(mode="instrumented", windows=diagnostic.WINDOWS)
    record["event_wait"] = dict(policy="blocking", end_event_requests=END_EVENT_REQUESTS)
    record["replay_contract"] = expected
    record["qualification_replay_checks"] = QUALIFICATION_REPLAY_CHECKS
    print(json.dumps(record, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
