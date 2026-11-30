"""Compare native replay bursts with CPU accounting only at window boundaries."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import factorial_contract as contract

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/vram-scaling"))
import design as d
from sustained_sensors import Observer

PLAN = json.loads((HERE / "plan.json").read_bytes())
d.QUAL = PLAN["qualification_seed"]
d.SEEDS = tuple(PLAN["timing_seeds"])
ORIGINAL_INIT = d.chain.base.Replay.__init__
ORIGINAL_BURST = d.chain.base.Replay.burst
ORIGINAL_WINDOW = d.chain.base.collect_window
ORIGINAL_VERIFY_OUTPUTS = d.chain.verify_outputs
END_EVENT_REQUESTS = []
QUALIFICATION_REPLAY_CHECKS = []
WINDOWS = []
WINDOW_ACTIVE = False
CONFIGURATION = None


def cpu_snapshot():
    for kind, directory in (("v2", "/sys/fs/cgroup"), ("v1", "/sys/fs/cgroup/cpu")):
        try:
            fields = {}
            for line in (Path(directory) / "cpu.stat").read_text().splitlines():
                name, value = line.split()
                fields[name] = int(value)
            return {"kind": kind, "values": fields}
        except (OSError, ValueError):
            continue
    return {"kind": "unavailable", "values": {}}


def window_only(runner, graphs, minimum_seconds, origin, *, rows):
    global WINDOW_ACTIVE
    if WINDOW_ACTIVE:
        raise ValueError("Nested window CPU accounting")
    if d.chain.base.Replay.burst is not ORIGINAL_BURST:
        raise ValueError("Window-only profile requires the exact native Replay.burst")
    WINDOW_ACTIVE = True
    kind = "measured" if len(WINDOWS) % 2 else "warmup"
    outer_start = contract.cpu_start()
    try:
        before = cpu_snapshot()
        inner_start = contract.cpu_start()
        window = ORIGINAL_WINDOW(runner, graphs, minimum_seconds, origin, rows=rows)
        inner = contract.cpu_finish(inner_start, contract.INNER_SCOPE, kind)
        after = cpu_snapshot()
        if d.chain.base.Replay.burst is not ORIGINAL_BURST:
            raise ValueError("Native Replay.burst changed during a window")
        observation = {
            "sequence": len(WINDOWS), "kind": kind,
            "minimum_seconds": minimum_seconds, "origin_perf_counter_s": origin,
            "wall_seconds": window["wall_seconds"], "cuda_ms": window["cuda_ms"],
            "normalized_rows": window["normalized_rows"],
            "cgroup_before": before, "cgroup_after": after,
            "native_burst_before": True, "native_burst_after": True,
            "cpu_envelope": inner,
        }
        WINDOWS.append(observation)
        outer = contract.cpu_finish(outer_start, contract.OUTER_SCOPE, kind)
        window["cpu_envelope"] = inner
        window["wrapper_cpu_envelope"] = outer
        observation["wrapper_cpu_envelope"] = outer
        return window
    finally:
        WINDOW_ACTIVE = False


@contextmanager
def configured_replay(configuration):
    previous = (d.chain.base.Replay.__init__, d.chain.base.Replay.burst,
                d.chain.base.collect_window)
    if previous[1] is not ORIGINAL_BURST:
        raise ValueError("Native burst method was already replaced")

    def initialize(self, torch, works):
        ORIGINAL_INIT(self, torch, works)
        request = dict(configuration["end_event_constructor"])
        self.end = torch.cuda.Event(**request)
        END_EVENT_REQUESTS.append(request)

    try:
        d.chain.base.Replay.__init__ = initialize
        d.chain.base.collect_window = window_only
        yield
    finally:
        (d.chain.base.Replay.__init__, d.chain.base.Replay.burst,
         d.chain.base.collect_window) = previous


def qualification_outputs(torch, runner, graphs, works, norm_weight, weights):
    backends = {id(graph): name for name, graph in graphs.items()}
    replays = CONFIGURATION["replay_contract"]["replays_per_stream_per_burst"]
    previous = d.chain.base.Replay.burst
    if previous is not ORIGINAL_BURST:
        raise ValueError("Qualification requires native Replay.burst before its temporary probe")

    def selected_burst(self, graph, requested):
        if requested != 1 or id(graph) not in backends:
            raise ValueError("Unexpected qualification replay call")
        milliseconds = ORIGINAL_BURST(self, graph, replays)
        QUALIFICATION_REPLAY_CHECKS.append({
            "backend": backends[id(graph)], "requested_replays": requested,
            "executed_replays": replays, "streams": len(self.streams),
            "normalized_rows": len(self.streams) * replays * d.chain.run.OPS * d.chain.ROWS,
            "cuda_ms": milliseconds,
        })
        return milliseconds

    d.chain.base.Replay.burst = selected_burst
    try:
        return ORIGINAL_VERIFY_OUTPUTS(torch, runner, graphs, works, norm_weight, weights)
    finally:
        d.chain.base.Replay.burst = previous


def main():
    global CONFIGURATION
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--width", type=int, choices=d.WIDTHS, required=True)
    ap.add_argument("--seed", type=int, choices=(d.QUAL, *d.SEEDS), required=True)
    ap.add_argument("--assets", type=Path, required=True)
    args = ap.parse_args()
    contract.require_registered(PLAN)
    if [args.rows, args.width] not in PLAN["shapes"]:
        raise ValueError("Unregistered shape")
    arm = os.environ["FACTORIAL_ARM"]
    CONFIGURATION = contract.configuration(PLAN, arm, args.rows, args.width)
    import torch
    qualification = None if args.seed == d.QUAL else json.loads(Path("qualified.json").read_bytes())
    if qualification is not None and qualification["configuration_contract"] != CONFIGURATION:
        raise ValueError("Qualification belongs to another factorial configuration")
    observer = None
    if args.seed == d.QUAL:
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        observer = Observer(uuid, time.perf_counter())
    previous_verify = d.chain.verify_outputs
    try:
        if args.seed == d.QUAL:
            d.chain.verify_outputs = qualification_outputs
        with contract.runtime(CONFIGURATION, d, d.chain.base), d.row_count(args.rows), configured_replay(CONFIGURATION):
            record = d.chain.checkpoint(args.seed, args.assets, qualification,
                                       os.environ["BENCH_REVISION"], workload=d.workload(args.width))
    finally:
        d.chain.verify_outputs = previous_verify
        if observer is not None:
            calibration = observer.finish()
    if observer is not None:
        record["qualification_nvml"] = calibration
    if not END_EVENT_REQUESTS:
        raise ValueError("No end-event constructor request was recorded")
    for probe in QUALIFICATION_REPLAY_CHECKS:
        checks = record["numerical"]["graph_checks"][probe["backend"]]
        serialized = json.dumps(checks, sort_keys=True, separators=(",", ":")).encode()
        probe["post_graph_checks_sha256"] = hashlib.sha256(serialized).hexdigest()
    record["diagnostics"] = dict(mode="window_only", burst_cpu=None, burst_stages=None, windows=WINDOWS)
    record["event_wait"] = dict(policy=CONFIGURATION["wait_policy"], end_event_requests=END_EVENT_REQUESTS)
    record["configuration_contract"] = CONFIGURATION
    record["replay_contract"] = CONFIGURATION["replay_contract"]
    record["qualification_replay_checks"] = QUALIFICATION_REPLAY_CHECKS
    print(json.dumps(record, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
