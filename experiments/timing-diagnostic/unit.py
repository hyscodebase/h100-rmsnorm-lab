"""Measure host call stages around the original coordinated replay operation."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/vram-scaling"))
import design as d
from sustained_sensors import Observer

WINDOWS = []
ACTIVE = None
ORIGINAL_BURST = d.chain.base.Replay.burst
ORIGINAL_WINDOW = d.chain.base.collect_window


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


def usage():
    return resource.getrusage(resource.RUSAGE_THREAD)


def instrumented_burst(self, graphs, repeats):
    if ACTIVE is None:
        return ORIGINAL_BURST(self, graphs, repeats)
    call_start = time.perf_counter_ns()
    thread_start, process_start, before = time.thread_time_ns(), time.process_time_ns(), usage()
    body_start = time.perf_counter_ns()
    self.begin.record(self.control)
    after_begin = time.perf_counter_ns()
    self.enqueue(graphs, self.begin, self.done, repeats)
    after_enqueue = time.perf_counter_ns()
    self.end.record(self.control)
    after_end = time.perf_counter_ns()
    self.end.synchronize()
    after_sync = time.perf_counter_ns()
    milliseconds = self.begin.elapsed_time(self.end)
    after_elapsed = time.perf_counter_ns()
    after = usage()
    trace = {
        "call_start_ns": call_start, "body_start_ns": body_start,
        "after_begin_ns": after_begin, "after_enqueue_ns": after_enqueue,
        "after_end_record_ns": after_end, "after_sync_ns": after_sync,
        "after_elapsed_ns": after_elapsed, "cuda_ms": milliseconds, "repeats": repeats,
        "thread_cpu_ns": time.thread_time_ns() - thread_start,
        "process_cpu_ns": time.process_time_ns() - process_start,
        "rusage": {
            "voluntary_switches": after.ru_nvcsw - before.ru_nvcsw,
            "involuntary_switches": after.ru_nivcsw - before.ru_nivcsw,
            "minor_faults": after.ru_minflt - before.ru_minflt,
            "major_faults": after.ru_majflt - before.ru_majflt,
        },
    }
    ACTIVE.append(trace)
    trace["call_end_ns"] = time.perf_counter_ns()
    return milliseconds


def instrumented_window(runner, graphs, minimum_seconds, origin, *, rows):
    global ACTIVE
    if ACTIVE is not None:
        raise ValueError("Nested replay instrumentation")
    before = cpu_snapshot()
    traces = []
    ACTIVE = traces
    try:
        window = ORIGINAL_WINDOW(runner, graphs, minimum_seconds, origin, rows=rows)
    finally:
        ACTIVE = None
    after = cpu_snapshot()
    index = len(WINDOWS)
    if len(traces) != len(window["bursts"]):
        raise ValueError("A measured burst was not instrumented")
    WINDOWS.append({
        "sequence": index, "kind": "measured" if index % 2 else "warmup",
        "minimum_seconds": minimum_seconds, "origin_perf_counter_s": origin,
        "wall_seconds": window["wall_seconds"], "cuda_ms": window["cuda_ms"],
        "normalized_rows": window["normalized_rows"], "trace": traces,
        "cgroup_before": before, "cgroup_after": after,
    })
    return window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--width", type=int, choices=d.WIDTHS, required=True)
    ap.add_argument("--seed", type=int, choices=(d.QUAL, 6101, 6102), required=True)
    ap.add_argument("--assets", type=Path, required=True)
    args = ap.parse_args()
    mode = os.environ["DIAGNOSTIC_MODE"]
    if mode not in ("original", "instrumented"):
        raise ValueError("Unknown diagnostic mode")
    if mode == "instrumented":
        d.chain.base.Replay.burst = instrumented_burst
        d.chain.base.collect_window = instrumented_window
    import torch
    qualification = None if args.seed == d.QUAL else json.loads(Path("qualified.json").read_bytes())
    observer = None
    if args.seed == d.QUAL:
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        observer = Observer(uuid, time.perf_counter())
    try:
        with d.row_count(args.rows):
            record = d.chain.checkpoint(args.seed, args.assets, qualification,
                                       os.environ["BENCH_REVISION"], workload=d.workload(args.width))
    finally:
        if observer is not None:
            calibration = observer.finish()
    if observer is not None:
        record["qualification_nvml"] = calibration
    record["diagnostics"] = {"mode": mode, "windows": WINDOWS}
    print(json.dumps(record, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
