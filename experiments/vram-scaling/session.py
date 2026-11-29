"""Start or resume the finite local supervisor for the November 29 extension."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import runner


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--pause", action="store_true")
    actions.add_argument("--resume", action="store_true")
    opts = ap.parse_args()
    runner.STATE.mkdir(parents=True, exist_ok=True)
    if opts.pause:
        runner.MARKER.touch()
        return
    if time.time() >= runner.d.END:
        raise SystemExit("This two-hour session is closed.")
    if opts.resume:
        runner.MARKER.unlink(missing_ok=True)
    supervisor = runner.STATE / "supervisor"
    supervisor.mkdir(exist_ok=True)
    (supervisor / ".worker.lock").touch(exist_ok=True)
    with runner.io_utils.lab.worker_lock(supervisor):
        while runner.io_utils.lab.worker_active(runner.STATE):
            if runner.MARKER.exists() or time.time() >= runner.d.END:
                return
            time.sleep(2)
        here = Path(__file__).resolve().parent
        if not runner.MARKER.exists():
            subprocess.run([sys.executable, str(here / "tail.py")], check=True)
        if not runner.MARKER.exists() and time.time() < runner.d.END:
            from tail import TAIL, SEED
            paths = (runner.d.ARTIFACT / "continuation/raw/records" /
                     f"paired-w{w}-s{SEED}.json" for w in TAIL)
            if not all(p.exists() for p in paths):
                raise SystemExit("The continuation did not close all three cells.")
            subprocess.run([sys.executable, str(here / "runner.py"), "--run"], check=True)


if __name__ == "__main__":
    main()
