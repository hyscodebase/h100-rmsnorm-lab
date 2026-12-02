"""Deliberately non-executing controller entry for the prospective design."""
import json
import sys

import design
import protocol


def main():
    # Loading and validating the local design is the only pre-gate operation.
    # The unconditional guard raises before paths, subprocesses, sockets,
    # native libraries or GPU modules can be touched.
    plan = design.load()
    try:
        protocol.require_execution_blocked(plan)
    except (RuntimeError, ValueError) as exc:
        sys.stderr.write(json.dumps({"status": "EXECUTION_BLOCKED", "reason": str(exc)}) + "\n")
        return 2
    raise AssertionError("The prospective controller must never reach execution")


if __name__ == "__main__":
    raise SystemExit(main())
