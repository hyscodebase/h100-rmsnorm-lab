"""Replay grouping and work-count invariants shared by execution and CPU audit."""
from contextlib import contextmanager


def work(rows, replays, streams, pairs_per_graph):
    graphs = streams * replays
    return {
        "strategy": f"r{replays}",
        "replays_per_stream_per_burst": replays,
        "streams": streams,
        "pairs_per_graph": pairs_per_graph,
        "cuda_graph_launches_per_burst": graphs,
        "normalized_rows_per_burst": graphs * pairs_per_graph * rows,
        "control_event_records_per_burst": 2,
        "stream_completion_event_records_per_burst": streams,
        "host_synchronize_calls_per_burst": 1,
    }


@contextmanager
def replay_count(replays, *modules):
    if replays not in (1, 8, 32):
        raise ValueError("Unregistered replay count")
    previous = {module: module.BURST_REPLAYS for module in modules}
    try:
        for module in previous:
            module.BURST_REPLAYS = replays
        yield
    finally:
        for module, value in previous.items():
            module.BURST_REPLAYS = value
