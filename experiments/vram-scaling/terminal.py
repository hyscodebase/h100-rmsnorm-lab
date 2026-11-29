"""Spend a final short interval on one predeclared high-memory numerical check."""

from datetime import datetime
import math
import time

import runner as r
import design as d


def main():
    d.ARTIFACT.mkdir(parents=True, exist_ok=True)
    dest = d.ARTIFACT / "terminal.json"
    if dest.exists() and r.read(dest).get("state") in ("saved", "insufficient_time", "closed"):
        return
    if r.MARKER.exists() or r.io_utils.lab.worker_active(r.STATE / "supervisor"):
        raise SystemExit("The primary collection has priority.")
    high = {int(w): v for w, v in r.read(d.ARTIFACT / "high-shapes.json").items()}
    with r.io_utils.lab.worker_lock(r.STATE):
        complete = 0
        next_shape = None
        for i, seed in enumerate(d.SEEDS):
            for rows, width in r.shape_order(high, i):
                p = r.RAW / "records" / (d.key(rows, width, seed) + ".json")
                if not p.exists() or r.read(p)["status"] != "measured":
                    next_shape = (rows, width)
                    break
            if next_shape:
                break
            complete += 1
        if complete < 3 or not next_shape:
            raise SystemExit("No optional interval after three complete primary seeds.")
        width = 12288
        rows = high[width]

        def qualified(n):
            return r.read(r.RAW / "records" / (d.key(n, width, d.QUAL) + ".json"))

        mid, _ = r.memory(qualified(d.MID))
        large = qualified(rows)
        used, total = r.memory(large)
        proposed = rows + (0.95 * total - used) * (rows - d.MID) / (used - mid)
        chosen = min(rows + 256, max(rows + 128, 128 * math.floor(proposed / 128 + 0.5)))

        def seconds(rec):
            return (
                datetime.fromisoformat(rec["finished_utc"]) - datetime.fromisoformat(rec["started_utc"])
            ).total_seconds()

        prior = [r.read(p) for p in (r.RAW / "records").glob(f"r{next_shape[0]}-w{next_shape[1]}-s*.json")]
        primary = min(seconds(u) for u in prior if u["status"] == "measured" and u["result"]["timing"]) + 7
        remaining = d.END - time.time()
        required = seconds(large) * chosen / rows + 12
        if remaining >= primary:
            raise SystemExit("The next primary checkpoint still fits.")
        record = {
            "checked_utc": r.io_utils.now(),
            "primary_rows_width": next_shape,
            "primary_required_s": primary,
            "available_s": remaining,
            "probe_required_s": required,
            "candidate_rows": chosen,
            "width": width,
            "seed": d.QUAL,
            "complete_primary_seeds": complete,
            "submissions": 0,
        }
        if remaining < required:
            record["state"] = "closed" if remaining <= 0 else "insufficient_time"
        else:
            record.update(state="submitting", submissions=1)
            r.io_utils.put(dest, record)
            out = r.run_one(chosen, width, d.QUAL)
            record.update(state="saved", status=out["status"], key=out["key"])
        r.io_utils.put(dest, record)
        print(record, flush=True)


if __name__ == "__main__":
    main()
