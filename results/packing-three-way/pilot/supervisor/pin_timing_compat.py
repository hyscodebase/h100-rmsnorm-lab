"""Work around branch-list whitespace in the pinned timing-pin generator.

This wrapper changes only how `git branch -r --contains` output is normalized.
All plan, record, publication, sample-count, hash, and calibration checks run in
analysis/packing-three-way/pin_timing.py unchanged.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "analysis/packing-three-way"))
import pin_timing

_pinned_git = pin_timing.git


def normalized_git(*args):
    output = _pinned_git(*args)
    if args[:3] == ("branch", "-r", "--contains"):
        return "\n".join(line.strip() for line in output.splitlines())
    return output


if __name__ == "__main__":
    pin_timing.git = normalized_git
    import json
    print(json.dumps(pin_timing.create(), indent=2))
