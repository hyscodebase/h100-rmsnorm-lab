"""Package the two published comparisons, their sensor samples and their frozen sources."""

import argparse
from collections import Counter
from datetime import datetime
import csv
from io import StringIO
import json
from pathlib import Path
import subprocess
import zipfile

import evidence
import study
from tables import csv_bytes


PROJECTION = "results/projection-paired"
WIDTH = "results/width-dispatch"


def commit(ref):
    return subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
                                   cwd=study.ROOT, text=True).strip()


def tree(revision, prefix):
    names = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", revision, "--", prefix], cwd=study.ROOT)
    return [p for p in names.decode().split("\0") if p]


def in_session(raw):
    start, end = [datetime.fromisoformat(raw[k]).timestamp() for k in ("started_utc", "finished_utc")]
    return study.BEGIN <= start <= end <= study.END


class Bundle:
    def __init__(self):
        self.files = {}
        self.origins = {}

    def add(self, name, data, origin):
        if name in self.files and self.files[name] != data:
            raise ValueError(f"Different payloads use the same archive path: {name}")
        self.files[name] = data
        self.origins[name] = origin
        return data

    def git(self, rev, name):
        return self.add(name, evidence.blob(rev, name), rev)

    def sources(self, rev, hashes):
        for name, digest in hashes.items():
            key = "sources/" + rev + "/" + name
            if key not in self.files:
                self.add(key, evidence.blob(rev, name), rev)
            if evidence.sha(self.files[key]) != digest:
                raise ValueError(f"Source digest differs: {key}")

    def save(self, path):
        rows = [{"path":name, "bytes":len(data), "sha256":evidence.sha(data), "origin":self.origins[name]}
                for name,data in sorted(self.files.items())]
        self.add("manifest.csv", csv_bytes(tuple(rows[0]), rows), "generated")
        self.add("SHA256SUMS", "".join(f"{evidence.sha(data)}  {name}\n" for name,data in sorted(self.files.items())).encode(), "generated")
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in sorted(self.files.items()):
                info = zipfile.ZipInfo(name, (2026, 11, 29, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=7)


def width_data(bundle, revision, device):
    for name in ("plans/width-dispatch.json", "experiments/width-dispatch/PLAN.md",
                 "experiments/width-dispatch/RESUME.md", WIDTH + "/PROGRESS.md", WIDTH + "/raw/source-pin.json"):
        bundle.git(revision, name)
    audit = json.loads(bundle.git(revision, WIDTH + "/raw/partial-audit.json"))
    carried = set(audit["predecessor"]["carried_units"])
    roots = {Path(case["raw_path"]).parent.parent.as_posix() for case in audit["checkpoint_results"] if case["checkpoint"] in carried}
    if len(roots) != 1 or not next(iter(roots)).startswith(WIDTH+"/raw/archives/"):
        raise ValueError("Expected a single predecessor archive for the accepted width units.")
    predecessor = roots.pop()
    for name in tree(revision, predecessor):
        if name.endswith(".json"):
            bundle.git(revision, name)
    for name in tree(revision, WIDTH + "/raw/attempts"):
        bundle.git(revision, name)
    rows = []
    comparisons = {(r["seed"],r["width"]):r for r in audit["checkpoint_comparisons"]}
    for item in audit["checkpoint_results"]:
        name = item["raw_path"]
        data = bundle.git(revision, name)
        raw = json.loads(data)
        receipt = str(Path(name).parent.parent / "attempts" / f'{item["checkpoint"]}-{item["attempt_id"]}.json')
        attempt = json.loads(bundle.git(revision, receipt))
        if attempt["checkpoint_sha256"] != evidence.sha(data) or attempt["producing_attempt_id"] != raw["producing_attempt_id"]:
            raise ValueError("Width receipt differs from the accepted raw data.")
        bundle.sources(raw["source_revision"], raw["source_sha256"])
        case = comparisons[(raw["seed"],raw["width"])]
        rates = {p["backend"]:p["logical_input_plus_output_GB_per_s"] for p in raw["sustained_phases"]}
        reference = max(rates["triton_4w_1r"], rates["triton_8w_1r"])
        for label, divisor in (("fastest_one_row",reference),("torch_compile",rates["torch_compile"])):
            gain = 100*(rates["triton_4w_4r"]/divisor-1)
            if abs(gain-case["gain_percent"][label]) > 1e-9:
                raise ValueError("Width gain differs from matched raw phase throughput.")
        current = in_session(raw)
        rows.append(dict(case=item["checkpoint"], measured_in_session=current, seed=raw["seed"], width=raw["width"],
                         rows=raw["rows"], **{k+"_GB_s":v for k,v in rates.items()},
                         gain_vs_fastest_1row_pct=case["gain_percent"]["fastest_one_row"],
                         gain_vs_compile_pct=case["gain_percent"]["torch_compile"], passes_both_5pct=case["qualifies"],
                         raw_path=name))
        for i, phase in enumerate(raw["sustained_phases"]):
            start, end = [datetime.fromisoformat(phase[k]) for k in ("phase_start_utc","phase_end_utc")]
            for s in phase["telemetry_samples"]:
                if s.get("query_utc") and start <= datetime.fromisoformat(s["query_utc"]) <= end:
                    device.append(("width_session" if current else "width_prior", item["checkpoint"], raw["seed"],
                                   raw["width"], phase["backend"], i, s["query_utc"], "nvidia-smi",
                                   s.get("gpu_busy_percent"),s.get("memory_busy_percent"),s.get("memory_used_mib"),
                                   s.get("power_w"),s.get("temperature_c"),None,None,None))
    if len(rows) != 24 or len(comparisons) != len(rows) or not audit["final_complete"]:
        raise ValueError("The bundle needs the final 24-case width audit.")
    bundle.add("tables/width-comparisons.csv", csv_bytes(tuple(rows[0]),rows), "derived from width raw phases")


def append_projection_samples(device, kind, key, width, raw):
    if not raw["timing"]:
        return
    timing = raw["timing"]
    backends = {b["id"]:b["backend"] for b in timing["blocks"]}
    for s in timing["telemetry"]["slots"]:
        if s["status"] != "sampled" or s.get("block") is None:
            continue
        v = s["values"]
        device.append((kind,key,raw["seed"],width,backends[s["block"]],s["block"],s["utc"],"NVML",v.get("gpu_busy_pct"),
                       v.get("memory_busy_pct"),v.get("vram_used_mib"),v.get("power_w"),v.get("temperature_c"),
                       v.get("sm_clock_mhz"),v.get("memory_clock_mhz"),v.get("power_limit_w")))


def projection_data(bundle, revision, device):
    for name in tree(revision, PROJECTION):
        if Path(name).suffix in (".json",".csv",".md"):
            bundle.git(revision, name)
    for name in ("plan.json", "PLAN.md", "BOOKEND.md", "session_report.py", "bundle.py"):
        bundle.git(revision, "experiments/projection-paired/"+name)
    bundle.add("verify.py",evidence.blob(revision,"experiments/projection-paired/verify_bundle.py"),revision)
    pin = json.loads(bundle.files[PROJECTION+"/source-pin.json"])
    bundle.sources(pin["campaign_revision"], {**pin["source_sha256"], **pin["controller_sha256"]})
    tail_pin = json.loads(bundle.files[PROJECTION+"/bookend/source-pin.json"])
    bundle.sources(tail_pin["revision"], tail_pin["files"])
    originals = {}
    for job in study.ordered_jobs():
        if not job.is_historical:
            continue
        name = study.historical_path(job).relative_to(study.ROOT).as_posix()
        raw = json.loads(bundle.git(pin["historical_tree"], name))
        originals[job.key] = raw
        bundle.sources(raw["code_revision"], raw["source_sha256"])
        append_projection_samples(device,"archived_original",job.key,job.width,raw)
    paths = [n for n in bundle.files if n.startswith((PROJECTION+"/raw/records/",PROJECTION+"/bookend/records/"))]
    for name in paths:
        rec = json.loads(bundle.files[name])
        raw = rec["result"]
        key = rec["key"]
        width = int(key.rsplit("-w",1)[1].split("-s")[0])
        kind = key.rsplit("-w",1)[0]
        prefix = str(Path(name).parent.parent / "attempts" / (key+"-"))
        attempts = [json.loads(payload) for p,payload in bundle.files.items() if p.startswith(prefix)]
        matches = [a for a in attempts if a.get("raw_sha256") == evidence.sha(bundle.files[name])
                   and a.get("producing_attempt_id") == rec["producing_attempt_id"] and a.get("outcome") in ("saved","recovered")]
        if len(matches) != 1 or not in_session(raw):
            raise ValueError("Projection record lacks an in-session timestamp or matching closing receipt.")
        if kind.startswith("historical") and raw["numerical"]["source_fingerprints"] != originals[key]["numerical"]["source_fingerprints"]:
            raise ValueError("Matched original input fingerprint differs.")
        if "/bookend/" in name:
            kind, key = "late_control", "late-"+key
        append_projection_samples(device,kind,key,width,raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width-revision",required=True)
    p.add_argument("--projection-revision",required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    width, projection = commit(args.width_revision), commit(args.projection_revision)
    bundle, samples = Bundle(), []
    width_data(bundle,width,samples)
    projection_data(bundle,projection,samples)
    units = list(csv.DictReader(StringIO(bundle.files[PROJECTION+"/session-units.csv"].decode())))
    counts = Counter(s[1] for s in samples if s[0] not in ("width_prior","archived_original"))
    if any(counts[u["unit"]] != int(u["in_period_samples"]) for u in units) or set(counts)-{u["unit"] for u in units}:
        raise ValueError("In-period sample export and per-unit session ledger disagree.")
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("collection","unit","seed","width","backend","phase_or_block_id","query_utc","source","gpu_busy_pct",
                     "memory_busy_pct","vram_used_mib","power_w","temperature_c","sm_clock_mhz","memory_clock_mhz","power_limit_w"))
    writer.writerows(sorted(samples,key=lambda s:(s[6],s[0],s[1])))
    bundle.add("tables/in-period-device-samples.csv",out.getvalue().encode(),"derived from original device observations")
    text = f"""# H100 comparison data, 2026-11-29

The two experiments ran on one NVIDIA H100 80GB HBM3. The five-hour session was 14:29:27 to 19:29:27 KST.
Open results/projection-paired/SESSION.md for the outcomes, session coverage and hourly device accounting.
The paired (fused versus tuned split) and width-dispatch (four-row versus one-row and torch.compile) workloads use different units.

* tables/width-comparisons.csv contains all 24 matched width/seed cases and a flag for today's additions.
* results/projection-paired/comparisons.csv gives absolute fused/split throughputs, matched originals, fresh gains and paired changes.
* results/projection-paired/periods.csv retains backend order, exact counts, wall times, CUDA events and telemetry coverage.
* tables/in-period-device-samples.csv contains {len(samples):,} original in-period readings. The collection column distinguishes archived originals, prior width measurements and current-session readings. Empty fields indicate that the observer did not supply the metric.
* results/projection-paired/raw, results/width-dispatch/raw and the three archived projection folders hold the underlying records. The width data include the retained predecessor and all 27 submissions, including the three failures before timing. Separate late controls, if collected, are under results/projection-paired/bookend.
* sources contains the recorded benchmark and controller bytes by full Git commit. The manifest gives the origin and byte digest of each member.

Width data commit: {width}
Projection data commit: {projection}

After extracting the archive, run `python3 verify.py` at its root to check SHA-256, reconstruct the paired and width gains from raw records, and reconcile the session device samples with the hourly and unit ledgers. Python 3.9 or later is sufficient.
"""
    bundle.add("README.md",text.encode(),"generated")
    bundle.save(args.output)
    print(f"{len(units)} verified session units, {len(samples)} observations, {len(bundle.files)} archive members.")


if __name__ == "__main__":
    main()
