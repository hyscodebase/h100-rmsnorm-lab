"""Verify four archived H100 studies against the exact sources used to measure them."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
NEIGHBORHOODS = "a02d05144f58b4764fab1c703136b976874167e3"
DISPATCH = "c22e8d6a76dcfc3c2c1c723e96b6f373ac821105"
CACHE_DATA = "experiments/rmsnorm-residual/vllm/input-load-cache-512-results"


def git(folder, *arguments):
    return subprocess.check_output(["git", "-C", str(folder), *arguments], text=True)


def verify_neighborhood(checkout, study, interval_key):
    auditor = runpy.run_path(str(checkout / "experiments" / study / "summarize.py"))
    measured = auditor["audit"]()
    published = json.loads((checkout / "results" / study / "raw/summary.json").read_bytes())
    if measured != published:
        raise ValueError(f"{study}: reconstructed measurements differ from the published summary")
    print(f"{study}: {measured['checkpoints']} checkpoints, {measured[interval_key]} timing intervals")


def verify():
    # Data must still match the published evidence even as the shared kernel and controller evolve.
    git(ROOT, "diff", "--no-ext-diff", "--exit-code", "--quiet", NEIGHBORHOODS, "--",
        "results/width-neighborhood", "results/throughput-neighborhood")
    git(ROOT, "diff", "--no-ext-diff", "--exit-code", "--quiet", DISPATCH, "--",
        CACHE_DATA, "results/width-dispatch")

    with tempfile.TemporaryDirectory(prefix="h100-evidence-") as temporary:
        checkout = Path(temporary) / "history"
        git(ROOT, "clone", "--quiet", "--local", "--shared", "--no-checkout", "--", str(ROOT), str(checkout))
        git(checkout, "checkout", "--quiet", "--detach", NEIGHBORHOODS)
        verify_neighborhood(checkout, "width-neighborhood", "timing_intervals")
        verify_neighborhood(checkout, "throughput-neighborhood", "total_intervals")

        git(checkout, "checkout", "--quiet", "--detach", DISPATCH)
        subprocess.run([sys.executable, "experiments/rmsnorm-residual/vllm/summarize_input_load_cache.py"],
                       cwd=checkout, check=True)
        git(checkout, "diff", "--exit-code", "--quiet", "HEAD", "--", CACHE_DATA)
        output = subprocess.check_output([sys.executable, "experiments/width-dispatch/summarize.py", "--final"],
                                         cwd=checkout, text=True)
        dispatch = json.loads(output)
        if not dispatch["final_complete"] or dispatch["successful_checkpoints"] != 24:
            raise ValueError("The width-dispatch screen requires all 24 successful checkpoints")
        print("width-dispatch: 24 verified checkpoints")


if __name__ == "__main__":
    verify()
