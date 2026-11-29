"""Run one qualified H100 shape with the pinned residual projection implementation."""
import argparse
import json
import os
from pathlib import Path
import time
import design as d
from sustained_sensors import Observer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--width", type=int, choices=d.WIDTHS, required=True)
    ap.add_argument("--seed", type=int, choices=(d.QUAL, *d.SEEDS), required=True)
    ap.add_argument("--assets", type=Path, required=True)
    args = ap.parse_args()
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
    print(json.dumps(record, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
