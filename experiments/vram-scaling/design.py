"""Registered shape, seed, memory calibration and two-hour window."""
from contextlib import contextmanager
from datetime import datetime
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/rmsnorm-residual/vllm"))
import projection_chain_run as chain

START = datetime.fromisoformat("2026-11-29T10:37:49+00:00").timestamp()
END = datetime.fromisoformat("2026-11-29T12:37:49+00:00").timestamp()
WIDTHS = (4096, 12288)
BASE, MID, QUAL = 512, 1536, 6100
SEEDS = tuple(range(6101, 6121))
PERIOD = 24
TARGET = 0.90
BAND = (0.85, 0.93)
ARTIFACT = ROOT / "results/vram-scaling"
SOURCES = (*chain.SOURCES, *(str((HERE / s).relative_to(ROOT)) for s in
           ("design.py", "unit.py", "remote.py", "PLAN.md")),
           "experiments/projection-paired/remote_driver.py")


def selected_rows(lower_rows, lower_mib, upper_rows, upper_mib, total_mib):
    slope = (upper_mib - lower_mib) / (upper_rows - lower_rows)
    if not math.isfinite(slope) or slope <= 0:
        raise ValueError("Cannot extrapolate from the two observed memory readings")
    projected = upper_rows + (TARGET * total_mib - upper_mib) / slope
    return max(MID + 128, min(6144, 128 * math.floor(projected / 128)))


def key(rows, width, seed):
    return f"r{rows}-w{width}-s{seed}"


def workload(width):
    return chain.Workload(width, QUAL, SEEDS, SOURCES, PERIOD)


@contextmanager
def row_count(rows):
    # The immutable 512-row reference reads this one module setting at run time.
    # Each remote process executes one shape. Restoring it also permits CPU replay.
    if rows < BASE or rows > 6144 or rows % 128:
        raise ValueError("Shape outside the registered row grid")
    previous = chain.ROWS
    chain.ROWS = rows
    try:
        yield
    finally:
        chain.ROWS = previous
