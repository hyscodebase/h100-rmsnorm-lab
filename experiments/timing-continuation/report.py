"""Audit the resumed units and keep cross-session comparisons explicit."""
import argparse
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import statistics
import sys

import campaign as c
from sustained_sensors import FIELDS as SENSOR_FIELDS

r = c.original
FUSED, SPLIT = r.d.chain.FUSED, r.d.chain.SPLIT
REFERENCE = "2f510378d874c864fe36fe15ae09f0b01259b689"


def stamp(value):
    return datetime.fromisoformat(value).timestamp()


def median(values):
    return statistics.median(values) if values else None


def receipt(path, record):
    attempts = list((r.RAW / "attempts").glob(path.stem + "-*.json"))
    entries = [r.read(p) for p in attempts]
    digest = r.ev.sha(path.read_bytes())
    closed = [
        item for item in entries
        if item.get("status") == "closed"
        and item.get("record_sha256") == digest
        and item.get("producing_attempt") == record["attempt"]
    ]
    producers = [
        item for item in entries
        if item.get("attempt") == record["attempt"] and not item.get("cache_only")
    ]
    if len(closed) != 1 or len(producers) != 1:
        raise ValueError("Missing unique producing/closing receipt for " + path.stem)
    return digest


def rates(timing):
    wall = timing["median_rows_per_second"]
    event = {
        backend: median([
            block["normalized_rows"] / (block["cuda_ms"] / 1000)
            for block in timing["blocks"] if block["backend"] == backend
        ])
        for backend in (SPLIT, FUSED)
    }
    return dict(
        split_rows_s=wall[SPLIT], fused_rows_s=wall[FUSED],
        wall_gain_pct=100 * (wall[FUSED] / wall[SPLIT] - 1),
        split_cuda_rows_s=event[SPLIT], fused_cuda_rows_s=event[FUSED],
        cuda_gain_pct=100 * (event[FUSED] / event[SPLIT] - 1),
    )


def order_rates(mode, rows, width, seed, timing):
    output = []
    for turn, sequence in enumerate(timing["order"]):
        blocks = {
            block["backend"]: block
            for block in timing["blocks"] if block["round"] == turn
        }
        if set(blocks) != {SPLIT, FUSED}:
            raise ValueError("A backend order is incomplete")
        split, fused = blocks[SPLIT], blocks[FUSED]
        split_wall = split["normalized_rows"] / split["wall_seconds"]
        fused_wall = fused["normalized_rows"] / fused["wall_seconds"]
        split_event = split["normalized_rows"] / (split["cuda_ms"] / 1000)
        fused_event = fused["normalized_rows"] / (fused["cuda_ms"] / 1000)
        output.append(dict(
            mode=mode, rows=rows, width=width, seed=seed, round=turn,
            first=sequence[0], second=sequence[1],
            split_rows_s=split_wall, fused_rows_s=fused_wall,
            wall_gain_pct=100 * (fused_wall / split_wall - 1),
            split_cuda_rows_s=split_event, fused_cuda_rows_s=fused_event,
            cuda_gain_pct=100 * (fused_event / split_event - 1),
        ))
    return output


def trace_rows(key, mode, rows, width, seed, result):
    diagnostic = result["diagnostics"]
    if diagnostic["mode"] != mode:
        raise ValueError("Diagnostic mode differs")
    timing = result["timing"]
    windows = diagnostic["windows"]
    if mode == "original" or timing is None:
        if windows:
            raise ValueError("Uninstrumented or qualification result contains timed traces")
        return [], []
    if len(windows) != 8:
        raise ValueError("Four warmups and four measured windows are required")
    output, window_rows = [], []
    fields = (
        "call_start_ns", "body_start_ns", "after_begin_ns", "after_enqueue_ns",
        "after_end_record_ns", "after_sync_ns", "after_elapsed_ns", "call_end_ns",
    )
    for index, window in enumerate(windows):
        kind = "warmup" if index % 2 == 0 else "measured"
        if window["sequence"] != index or window["kind"] != kind:
            raise ValueError("Diagnostic window order differs")
        block = timing["blocks"][index // 2]
        reference = block["warmup"] if kind == "warmup" else block
        trace = window["trace"]
        if len(trace) != len(reference["bursts"]):
            raise ValueError("Trace does not cover the original burst sequence")
        for name in ("wall_seconds", "cuda_ms", "normalized_rows"):
            if not math.isclose(window[name], reference[name], rel_tol=1e-12, abs_tol=1e-6):
                raise ValueError("Diagnostic window differs for " + name)
        if not math.isclose(sum(call["cuda_ms"] for call in trace), window["cuda_ms"], abs_tol=1e-6):
            raise ValueError("Traced event times differ")
        window_rows.append(dict(
            key=key, mode=mode, rows=rows, width=width, seed=seed,
            sequence=index, kind=kind, backend=block["backend"],
            wall_seconds=window["wall_seconds"], cuda_seconds=window["cuda_ms"] / 1000,
            normalized_rows=window["normalized_rows"], trace_calls=len(trace),
            cgroup_before=json.dumps(window["cgroup_before"], sort_keys=True),
            cgroup_after=json.dumps(window["cgroup_after"], sort_keys=True),
        ))
        for call_index, (call, burst) in enumerate(zip(trace, reference["bursts"], strict=True)):
            times = [call[name] for name in fields]
            if any(not isinstance(t, int) for t in times) or times != sorted(times):
                raise ValueError("Nonmonotonic or missing host stage timestamp")
            if call["repeats"] != r.d.chain.base.BURST_REPLAYS:
                raise ValueError("Burst replay count differs")
            if not math.isclose(call["cuda_ms"], burst["cuda_ms"], abs_tol=1e-6):
                raise ValueError("Burst event timing differs")
            deltas = [right - left for left, right in zip(times, times[1:])]
            wall_ns = times[-1] - times[0]
            if sum(deltas) != wall_ns:
                raise ValueError("Host stage spans do not reconstruct the call")
            usage = call["rusage"]
            if any(usage[n] < 0 for n in (
                "voluntary_switches", "involuntary_switches", "minor_faults", "major_faults"
            )):
                raise ValueError("Negative resource counter change")
            output.append(dict(
                key=key, mode=mode, rows=rows, width=width, seed=seed,
                window=index, kind=kind, backend=block["backend"], call=call_index,
                call_start_ns=times[0], call_end_ns=times[-1], cuda_seconds=call["cuda_ms"] / 1000,
                call_wall_seconds=wall_ns / 1e9,
                prefix_seconds=deltas[0] / 1e9, begin_record_seconds=deltas[1] / 1e9,
                enqueue_seconds=deltas[2] / 1e9, end_record_seconds=deltas[3] / 1e9,
                synchronize_seconds=deltas[4] / 1e9, elapsed_query_seconds=deltas[5] / 1e9,
                suffix_seconds=deltas[6] / 1e9,
                thread_cpu_seconds=call["thread_cpu_ns"] / 1e9,
                process_cpu_seconds=call["process_cpu_ns"] / 1e9,
                unclassified_wall_minus_thread_cpu_seconds=(wall_ns - call["thread_cpu_ns"]) / 1e9,
                **usage,
            ))
    return output, window_rows


def audit():
    revision, controller, historical_revision, manifest, _ = c.campaign_sources()
    expected = list(c.jobs())
    keys = [c.key(*job) for job in expected]
    units, cases, periods, samples, traces, windows = [], [], [], [], [], []
    mode_orders = []
    scheduled = sampled = missed = 0
    baseline_files = {}
    for path in sorted((r.RAW / "records").glob("*.json")):
        if path.stem not in keys:
            raise ValueError("Unregistered checkpoint " + path.stem)
        mode, rows, width, seed = expected[keys.index(path.stem)]
        c.select_mode(mode)
        record = r.read(path)
        c.validate(rows, width, seed, record, r.qualification_bytes(rows, width, seed))
        digest = receipt(path, record)
        units.append(dict(
            key=path.stem, mode=mode, rows=rows, width=width, seed=seed,
            status=record["status"], started_utc=record["started_utc"],
            finished_utc=record["finished_utc"], sha256=digest,
            compute_processes_before=record.get("before", {}).get("compute_processes"),
            compute_processes_after=record.get("after", {}).get("compute_processes"),
        ))
        if record["status"] != "measured":
            continue
        base_name = f"results/vram-scaling/raw/records/r{rows}-w{width}-s{seed}.json"
        base_bytes = (c.ROOT / base_name).read_bytes()
        if base_bytes != r.ev.blob(REFERENCE, base_name):
            raise ValueError("Historical input evidence changed")
        baseline_files[base_name] = r.ev.sha(base_bytes)
        result = record["result"]
        extra, window_data = trace_rows(path.stem, mode, rows, width, seed, result)
        traces.extend(extra)
        windows.extend(window_data)
        timing = result["timing"]
        if timing:
            cases.append(dict(key=path.stem, mode=mode, rows=rows, width=width, seed=seed, **rates(timing)))
            mode_orders.extend(order_rates(mode, rows, width, seed, timing))
            for block in timing["blocks"]:
                slots = [
                    s for s in timing["telemetry"]["slots"]
                    if s["status"] == "sampled" and s.get("block") == block["id"]
                ]
                points = [(s["query_start_s"] + s["query_end_s"]) / 2 for s in slots]
                boundaries = [block["start_s"], *points, block["end_s"]]
                periods.append(dict(
                    key=path.stem, mode=mode, rows=rows, width=width, seed=seed,
                    round=block["round"], position=block["position"], backend=block["backend"],
                    started_utc=block["started_utc"], finished_utc=block["finished_utc"],
                    wall_seconds=block["wall_seconds"], cuda_seconds=block["cuda_ms"] / 1000,
                    normalized_rows=block["normalized_rows"], in_period_samples=len(slots),
                    maximum_query_gap_s=max(b-a for a,b in zip(boundaries,boundaries[1:])),
                ))
            telemetry = timing["telemetry"]
        else:
            telemetry = result["qualification_nvml"]
        for slot in telemetry["slots"]:
            scheduled += 1
            sampled += slot["status"] == "sampled"
            missed += slot["status"] == "missed"
            if slot["status"] not in ("sampled", "missed"):
                raise ValueError("Unknown sensor slot state")
            if slot["status"] == "sampled":
                samples.append(dict(
                    key=path.stem, mode=mode, rows=rows, width=width, seed=seed,
                    utc=slot["utc"], slot=slot["slot"], block=slot.get("block"),
                    in_period=bool(timing and slot.get("block") is not None),
                    **slot["values"],
                ))
    units.sort(key=lambda u: stamp(u["started_utc"]))
    if [u["key"] for u in units] != keys[:len(units)]:
        raise ValueError("Accepted checkpoints differ from prescribed queue")
    if any(stamp(a["finished_utc"]) > stamp(b["started_utc"]) for a,b in zip(units,units[1:])):
        raise ValueError("Checkpoint intervals overlap")
    orders = []
    order_keys = sorted({
        (row["rows"], row["width"], row["seed"], row["round"]) for row in mode_orders
    })
    rate_fields = (
        "split_rows_s", "fused_rows_s", "wall_gain_pct",
        "split_cuda_rows_s", "fused_cuda_rows_s", "cuda_gain_pct",
    )
    for rows, width, seed, turn in order_keys:
        group = {
            row["mode"]: row for row in mode_orders
            if (row["rows"], row["width"], row["seed"], row["round"])
            == (rows, width, seed, turn)
        }
        first = next(iter(group.values()))
        if any((row["first"], row["second"]) != (first["first"], first["second"])
               for row in group.values()):
            raise ValueError("Matched modes changed backend order")
        item = dict(
            rows=rows, width=width, seed=seed, round=turn,
            first=first["first"], second=first["second"],
            complete_mode_pair=set(group) == {"original", "instrumented"},
        )
        for mode, row in group.items():
            item.update({mode + "_" + name: row[name] for name in rate_fields})
        if item["complete_mode_pair"]:
            item["wall_gain_change_pp"] = (
                group["instrumented"]["wall_gain_pct"] - group["original"]["wall_gain_pct"]
            )
            item["cuda_gain_change_pp"] = (
                group["instrumented"]["cuda_gain_pct"] - group["original"]["cuda_gain_pct"]
            )
        orders.append(item)
    pairs = []
    for rows, width, seed in sorted({(v["rows"],v["width"],v["seed"]) for v in cases}):
        group = {v["mode"]:v for v in cases if (v["rows"],v["width"],v["seed"])==(rows,width,seed)}
        if set(group) != {"original","instrumented"}:
            continue
        old, new = group["original"], group["instrumented"]
        pairs.append(dict(
            rows=rows, width=width, seed=seed,
            original_wall_gain_pct=old["wall_gain_pct"], instrumented_wall_gain_pct=new["wall_gain_pct"],
            wall_gain_change_pp=new["wall_gain_pct"]-old["wall_gain_pct"],
            original_cuda_gain_pct=old["cuda_gain_pct"], instrumented_cuda_gain_pct=new["cuda_gain_pct"],
            cuda_gain_change_pp=new["cuda_gain_pct"]-old["cuda_gain_pct"],
            split_rate_change_pct=100*(new["split_rows_s"]/old["split_rows_s"]-1),
            fused_rate_change_pct=100*(new["fused_rows_s"]/old["fused_rows_s"]-1),
        ))
    measured_traces = [t for t in traces if t["kind"]=="measured"]
    stage_fields = (
        "prefix_seconds","begin_record_seconds","enqueue_seconds","end_record_seconds",
        "synchronize_seconds","elapsed_query_seconds","suffix_seconds","call_wall_seconds",
        "thread_cpu_seconds","process_cpu_seconds","unclassified_wall_minus_thread_cpu_seconds",
    )
    stage_summary = {}
    for name in stage_fields:
        values = [t[name] for t in measured_traces]
        stage_summary[name] = dict(total=sum(values),median=median(values),maximum=max(values,default=None))
    active_samples = [s for s in samples if s["in_period"]]
    def values(name):
        return [s[name] for s in active_samples if s.get(name) is not None]
    validator_files = {
        Path(m.__file__).resolve() for m in tuple(sys.modules.values())
        if getattr(m,"__file__",None) and Path(m.__file__).suffix==".py"
        and Path(m.__file__).resolve().is_relative_to(c.ROOT)
    }
    inventory = {c.PIN,*validator_files,*[p for p in r.RAW.rglob("*") if p.is_file()]}
    inventory.update(c.ROOT/n for n in controller)
    inventory.update(c.ROOT/n for n in baseline_files)
    summary = dict(
        campaign_revision=revision,controller_sha256=controller,
        historical_revision=historical_revision,historical_source_sha256=manifest,
        historical_file_sha256=baseline_files,
        validator_sha256={str(p.relative_to(c.ROOT)):r.ev.sha(p.read_bytes()) for p in sorted(validator_files)},
        registered_start_utc=c.PLAN["start_utc"],registered_end_utc=c.PLAN["end_utc"],
        closed_units=len(units),qualification_units=sum(
            u["seed"]==6100 and u["status"]=="measured" for u in units
        ),
        timing_units=len(cases),registered_timing_units=sum(job[-1]!=6100 for job in expected),
        complete_mode_pairs=len(pairs),failed_units=[u["key"] for u in units if u["status"]!="measured"],
        matched_backend_orders=sum(row["complete_mode_pair"] for row in orders),
        timing_coverage=[
            dict(
                rows=rows, width=width,
                timing_units=sum((v["rows"], v["width"]) == (rows, width) for v in cases),
                complete_mode_pairs=sum(
                    (v["rows"], v["width"]) == (rows, width) for v in pairs
                ),
            )
            for rows, width in c.PLAN["shapes"]
        ],
        missing_units=[key for key in keys if key not in {u["key"] for u in units}],
        stage_summary=stage_summary,measured_trace_calls=len(measured_traces),
        sensor_slots=dict(scheduled=scheduled,sampled=sampled,missed=missed),
        resources=dict(
            checkpoint_wall_minutes=sum(stamp(u["finished_utc"])-stamp(u["started_utc"]) for u in units)/60,
            period_wall_minutes=sum(p["wall_seconds"] for p in periods)/60,
            cuda_minutes=sum(p["cuda_seconds"] for p in periods)/60,
            periods=len(periods),in_period_samples=len(active_samples),
            median_gpu_busy_pct=median(values("gpu_busy_pct")),median_power_w=median(values("power_w")),
            peak_period_vram_mib=max(values("vram_used_mib"),default=None),
            peak_temperature_c=max(values("temperature_c"),default=None),
            maximum_query_gap_s=max((p["maximum_query_gap_s"] for p in periods),default=None),
            observed_field_counts={name:len(values(name)) for name in SENSOR_FIELDS},
        ),
    )
    return units,cases,pairs,periods,samples,traces,windows,orders,summary,inventory



def continuation_provenance():
    inventory = {c.ROOT / name for name in c.wrapper_sources()}
    entries = []
    for mode, rows, width, seed in c.jobs():
        c.select_mode(mode)
        payload = c.qualification_bytes(rows, width, seed)
        filename = c.key(mode, rows, width, c.PLAN["qualification_seed"]) + ".json"
        source = "results/timing-diagnostic/raw/records/" + filename
        inventory.add(c.ROOT / source)
        copied = c.OUT / "reused-qualifications" / filename
        if copied.exists():
            if copied.read_bytes() != payload + bytes([10]):
                raise ValueError("Copied qualification payload differs")
            inventory.add(copied)
        entries.append(dict(
            file=filename, mode=mode, rows=rows, width=width,
            qualification_revision=c.PLAN["qualification_revision"],
            qualification_sha256=r.ev.sha(payload),
            wrapper_revision=c.PLAN["wrapper_revision"],
        ))
    index = c.OUT / "reused-qualifications.json"
    if index.exists():
        if r.read(index) != entries:
            raise ValueError("Reused qualification index differs")
        inventory.add(index)
    return entries, inventory


def prior_records():
    folder = c.ROOT / "results/timing-diagnostic/raw/records"
    revision = c.PLAN["qualification_revision"]
    old_plan = json.loads(c.wrapper_sources()["experiments/timing-diagnostic/plan.json"])
    manifest = c.benchmark_sources()[1]
    wrapper = {name:r.ev.sha(data) for name,data in c.wrapper_sources().items()}
    accepted, inventory = [], set()
    for path in sorted(folder.glob("*.json")):
        data = path.read_bytes()
        if data != r.ev.blob(revision, str(path.relative_to(c.ROOT))):
            raise ValueError("Prior diagnostic record differs from published bytes")
        record = json.loads(data)
        result = record["result"]
        if result["seed"] == c.PLAN["qualification_seed"]:
            continue
        if record["status"] != "measured":
            raise ValueError("Prior timing record failed")
        mode, rows, width, seed = record["mode"], result["rows"], int(record["key"].split("-w",1)[1].split("-",1)[0]), result["seed"]
        if (record["campaign_revision"] != c.PLAN["wrapper_revision"]
                or record["revision"] != c.PLAN["historical_revision"]
                or record["controller_manifest_sha256"] != r.ev.sha(r.ev.canonical(wrapper))
                or record["key"] != c.key(mode,rows,width,seed)
                or not stamp(old_plan["start_utc"]) <= stamp(record["started_utc"])
                    <= stamp(record["finished_utc"]) <= stamp(old_plan["end_utc"])):
            raise ValueError("Prior diagnostic provenance or window differs")
        c.select_mode(mode)
        qualification = c.qualification_bytes(rows,width,seed)
        inventory.add(c.ROOT / "results/timing-diagnostic/raw/records" / (c.key(mode,rows,width,c.PLAN["qualification_seed"])+".json"))
        if record["qualification_sha256"] != r.ev.sha(qualification):
            raise ValueError("Prior qualification identity differs")
        with r.d.row_count(rows):
            r.checks.verify_record(result,seed,r.read(r.d.chain.ANCHOR),manifest,
                                  c.PLAN["historical_revision"],workload=r.d.workload(width))
        c.verify_diagnostics(result,mode)
        historical = c.historical(rows,width,seed)
        for field in ("source_fingerprints","capture_audits"):
            if result["numerical"][field] != historical["numerical"][field]:
                raise ValueError("Prior input or binary identity differs")
        attempts = c.ROOT / "results/timing-diagnostic/raw/attempts"
        closed = []
        for attempt in attempts.glob(path.stem+"-*.json"):
            raw = attempt.read_bytes()
            if raw != r.ev.blob(revision,str(attempt.relative_to(c.ROOT))):
                raise ValueError("Prior submission receipt differs")
            entry = json.loads(raw)
            inventory.add(attempt)
            if (entry.get("status")=="closed" and entry.get("record_sha256")==r.ev.sha(data)
                    and entry.get("producing_attempt")==record["attempt"]):
                closed.append(entry)
        if len(closed)!=1:
            raise ValueError("Prior record lacks its unique closing receipt")
        inventory.add(path)
        accepted.append((record,result,r.ev.sha(data)))
    if len(accepted)!=5:
        raise ValueError("The closed prior study must retain exactly five timing runs")
    return accepted,inventory


def cumulative_exports(units,cases):
    old,inventory = prior_records()
    combined,order_rows_all,trace_rows_all = [],[],[]
    material = [
        ("closed-22-window",record,result,digest)
        for record,result,digest in old
    ]
    for unit in units:
        if unit["status"]!="measured":
            continue
        record = r.read(r.RAW/"records"/(unit["key"]+".json"))
        material.append(("continuation",record,record["result"],unit["sha256"]))
    for origin,record,result,digest in material:
        mode,rows,width,seed = record["mode"],result["rows"],int(record["key"].split("-w",1)[1].split("-",1)[0]),result["seed"]
        item=dict(origin=origin,key=record["key"],mode=mode,rows=rows,width=width,seed=seed,
                  started_utc=record["started_utc"],finished_utc=record["finished_utc"],
                  record_sha256=digest,controller_revision=record["campaign_revision"],
                  benchmark_revision=record["revision"],**rates(result["timing"]))
        combined.append(item)
        for order in order_rates(mode,rows,width,seed,result["timing"]):
            order_rows_all.append(dict(origin=origin,**order))
        traces,_=trace_rows(record["key"],mode,rows,width,seed,result)
        trace_rows_all.extend(dict(origin=origin,**trace) for trace in traces)
    pair_rows=[]
    for rows,width,seed in sorted({(v["rows"],v["width"],v["seed"]) for v in combined}):
        group={v["mode"]:v for v in combined if (v["rows"],v["width"],v["seed"])==(rows,width,seed)}
        item=dict(rows=rows,width=width,seed=seed,complete_mode_pair=set(group)=={"original","instrumented"})
        for mode,value in group.items():
            item[mode+"_origin"]=value["origin"]
            item[mode+"_started_utc"]=value["started_utc"]
            item[mode+"_wall_gain_pct"]=value["wall_gain_pct"]
            item[mode+"_cuda_gain_pct"]=value["cuda_gain_pct"]
        if item["complete_mode_pair"]:
            a,b=group["original"],group["instrumented"]
            item.update(cross_session=a["origin"]!=b["origin"],
                        mode_start_gap_seconds=abs(stamp(a["started_utc"])-stamp(b["started_utc"])),
                        wall_gain_change_pp=b["wall_gain_pct"]-a["wall_gain_pct"],
                        cuda_gain_change_pp=b["cuda_gain_pct"]-a["cuda_gain_pct"])
        pair_rows.append(item)
    return combined,pair_rows,order_rows_all,trace_rows_all,inventory


def cumulative_text(pairs):
    lines=["","## Coverage across the two collections","",
           "The earlier study retains its original five-of-eight result. The continuation adds its registered units as they finish. Rows below keep their collection origins. The wide pair spans two sessions and includes its elapsed start-time gap. Temporal variation remains part of every mode contrast.","",
           "| Rows | Output width | Seed | Both modes | Original origin | Instrumented origin | Cross-session | Start gap, seconds |",
           "|---:|---:|---:|:---:|---|---|:---:|---:|"]
    for pair in pairs:
        lines.append(
            f'| {pair["rows"]:,} | {pair["width"]:,} | {pair["seed"]} | '
            f'{pair["complete_mode_pair"]} | {pair.get("original_origin","pending")} | '
            f'{pair.get("instrumented_origin","pending")} | {pair.get("cross_session","pending")} | '
            f'{fmt(pair.get("mode_start_gap_seconds"))} |'
        )
    lines.extend(["","[All timing cases with origin and source hashes](cumulative-cases.csv) · [Cross-session mode comparisons](cumulative-pairs.csv) · [All backend orders](cumulative-orders.csv) · [All host traces](cumulative-traces.csv)",""])
    return ("\n".join(lines)).encode()


def csv_bytes(rows, fields):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def fmt(value):
    return "—" if value is None else f"{value:+.3f}"


def report_text(summary, pairs):
    lines=[
        "# H100 timing diagnostic continuation","",
        f'The continuation is {summary["state"]}. '
        f'{summary["timing_units"]}/{summary["registered_timing_units"]} new timing units have closed receipts. '
        'Three published mode-specific qualification objects are reused with source and payload hashes. '
        f'The number of complete mode comparisons within this continuation is {summary["complete_mode_pairs"]}.',"",
        "The original mode retains the prior Replay.burst body and collection window. The instrumented mode records its host stages, thread/process CPU time and resource-counter changes, with cgroup snapshots outside its windows. These cgroup boundaries are instrumented-mode observations. Both modes retain the same inputs, residual kernel binaries, backend order and four 24-second measured periods. Every accepted measured unit passed the four-output and immutable-input checks. The reused mode-specific qualifications and frozen measurement-wrapper identities are retained.","",
        "| Registered rows | Output width | Completed timing units | Complete mode pairs |",
        "|---:|---:|---:|---:|",
    ]
    for coverage in summary["timing_coverage"]:
        lines.append(
            f'| {coverage["rows"]:,} | {coverage["width"]:,} | '
            f'{coverage["timing_units"]} | {coverage["complete_mode_pairs"]} |'
        )
    lines.extend([
        "",
        "| Rows | Output width | Seed | Original wall gain | Instrumented wall gain | Change, pp | Original event gain | Instrumented event gain |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pair in pairs:
        lines.append(
            f'| {pair["rows"]:,} | {pair["width"]:,} | {pair["seed"]} | {fmt(pair["original_wall_gain_pct"])}% | {fmt(pair["instrumented_wall_gain_pct"])}% | {fmt(pair["wall_gain_change_pp"])} | {fmt(pair["original_cuda_gain_pct"])}% | {fmt(pair["instrumented_cuda_gain_pct"])}% |'
        )
    lines.extend([
        "","[Every mode rate](cases.csv) · [Matched mode perturbation](pairs.csv) · [Both backend orders](orders.csv) · [Measured periods](periods.csv) · [Host-call traces](traces.csv) · [Window and cgroup boundaries](windows.csv)","",
        "The backend-order table gives both absolute rates and gains for every completed mode/order. A missing partner is left blank until its complete measurement is available. Per-order gain changes use matched rounds and the same first/second backend sequence.","",
        "The event-rate diagnostic uses each backend's median of two period values, normalized rows divided by coordinated CUDA-event seconds. Mode comparisons are paired, descriptive measurements at the registered seeds. The added counters can perturb host execution.","",
        "## Recorded host stages","",
        f'{summary["measured_trace_calls"]} instrumented calls belong to measured periods. Warm-up traces remain in the export with their own kind.',"",
        "| Stage or counter | Total seconds | Median call seconds | Maximum call seconds |",
        "|---|---:|---:|---:|",
    ])
    for name, result in summary["stage_summary"].items():
        lines.append(f'| {name} | {fmt(result["total"])} | {fmt(result["median"])} | {fmt(result["maximum"])} |')
    lines.extend([
        "",
        "Host stage wall spans overlap CUDA execution. A synchronization wall span can include GPU work and other delays. Wall time minus calling-thread CPU time is unclassified blocking or off-CPU time. These observations alone do not identify a scheduler, driver or device cause. Thread CPU, process CPU, context-switch/fault counters and cgroup snapshots retain their recorded scopes.","",
    ])
    resource=summary["resources"]
    if resource["periods"]:
        lines.extend([
            f'The closed checkpoint intervals cover {resource["checkpoint_wall_minutes"]:.2f} minutes. {resource["periods"]} measured periods contain {resource["cuda_minutes"]:.2f} CUDA-event minutes and {resource["period_wall_minutes"]:.2f} wall minutes.',"",
            f'{resource["in_period_samples"]} in-period NVML samples have median GPU activity {resource["median_gpu_busy_pct"]}%, median power {resource["median_power_w"]} W and peak residency {resource["peak_period_vram_mib"]/1024:.2f} GiB. Per-period sample counts and boundary-inclusive gaps are retained. Aggregate samples describe the observations.',"",
        ])
    slots=summary["sensor_slots"]
    lines.extend([
        f'Across this continuation, {slots["sampled"]}/{slots["scheduled"]} scheduled NVML slots were sampled and {slots["missed"]} were missed. Original slot errors and missing fields remain in the raw JSON.',"",
        f'{len(summary["missing_units"])} registered units remain uncompleted. Failed units and missing keys are listed in the summary. Complete measured cases alone enter mode comparisons.',"",
        "[Protocol](../../experiments/timing-continuation/PLAN.md) · [Source pin](source-pin.json) · [Summary](summary.json) · [Closed units](units.csv) · [Device observations](device-samples.csv) · [SHA-256 inventory](SHA256SUMS)","",
        "Rebuild with python3 experiments/timing-continuation/report.py and add --closed at collection closure. Use --verify to reconstruct the exports and compare their bytes. The verifier checks frozen source identities, original checkpoint bytes, scientific gates, traces, closing receipts, queue order and nonoverlapping checkpoint intervals.","",
    ])
    return "\n".join(lines).encode()


TABLE_FIELDS={
    "units.csv":["key","mode","rows","width","seed","status","started_utc","finished_utc","sha256","compute_processes_before","compute_processes_after"],
    "cases.csv":["key","mode","rows","width","seed","split_rows_s","fused_rows_s","wall_gain_pct","split_cuda_rows_s","fused_cuda_rows_s","cuda_gain_pct"],
    "pairs.csv":["rows","width","seed","original_wall_gain_pct","instrumented_wall_gain_pct","wall_gain_change_pp","original_cuda_gain_pct","instrumented_cuda_gain_pct","cuda_gain_change_pp","split_rate_change_pct","fused_rate_change_pct"],
    "periods.csv":["key","mode","rows","width","seed","round","position","backend","started_utc","finished_utc","wall_seconds","cuda_seconds","normalized_rows","in_period_samples","maximum_query_gap_s"],
    "device-samples.csv":["key","mode","rows","width","seed","utc","slot","block","in_period",*SENSOR_FIELDS],
    "traces.csv":["key","mode","rows","width","seed","window","kind","backend","call","call_start_ns","call_end_ns","cuda_seconds","call_wall_seconds","prefix_seconds","begin_record_seconds","enqueue_seconds","end_record_seconds","synchronize_seconds","elapsed_query_seconds","suffix_seconds","thread_cpu_seconds","process_cpu_seconds","unclassified_wall_minus_thread_cpu_seconds","voluntary_switches","involuntary_switches","minor_faults","major_faults"],
    "windows.csv":["key","mode","rows","width","seed","sequence","kind","backend","wall_seconds","cuda_seconds","normalized_rows","trace_calls","cgroup_before","cgroup_after"],
    "orders.csv":[
        "rows","width","seed","round","first","second","complete_mode_pair",
        "original_split_rows_s","original_fused_rows_s","original_wall_gain_pct",
        "original_split_cuda_rows_s","original_fused_cuda_rows_s","original_cuda_gain_pct",
        "instrumented_split_rows_s","instrumented_fused_rows_s","instrumented_wall_gain_pct",
        "instrumented_split_cuda_rows_s","instrumented_fused_cuda_rows_s","instrumented_cuda_gain_pct",
        "wall_gain_change_pp","cuda_gain_change_pp",
    ],
}


def build(closed=False, verify=False):
    units,cases,pairs,periods,samples,traces,windows,orders,summary,inventory=audit()
    if verify:
        closed=r.read(c.OUT/"summary.json")["state"] in ("closed","complete")
    all_succeeded = not summary["missing_units"] and not summary["failed_units"]
    summary["state"]="complete" if all_succeeded else "closed" if closed else "collecting"
    tables=(units,cases,pairs,periods,samples,traces,windows,orders)
    outputs={name:csv_bytes(rows,TABLE_FIELDS[name]) for name,rows in zip(TABLE_FIELDS,tables,strict=True)}
    reused,reused_inventory=continuation_provenance()
    combined,cross_pairs,combined_orders,combined_traces,old_inventory=cumulative_exports(units,cases)
    inventory.update(reused_inventory|old_inventory)
    summary["reused_qualifications"]=reused
    summary["measurement_wrapper_revision"]=c.PLAN["wrapper_revision"]
    summary["measurement_wrapper_sha256"]={name:r.ev.sha(data) for name,data in c.wrapper_sources().items()}
    summary["cumulative_timing_units"]=len(combined)
    summary["cumulative_complete_mode_pairs"]=sum(p["complete_mode_pair"] for p in cross_pairs)
    cumulative_tables={
        "cumulative-cases.csv":combined,
        "cumulative-pairs.csv":cross_pairs,
        "cumulative-orders.csv":combined_orders,
        "cumulative-traces.csv":combined_traces,
    }
    for name,rows in cumulative_tables.items():
        fields=list(dict.fromkeys(field for row in rows for field in row))
        outputs[name]=csv_bytes(rows,fields)
    outputs["summary.json"]=(json.dumps(summary,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    outputs["REPORT.md"]=report_text(summary,pairs)+cumulative_text(cross_pairs)
    payloads={str(p.relative_to(c.ROOT)):p.read_bytes() for p in inventory}
    payloads.update({str((c.OUT/n).relative_to(c.ROOT)):data for n,data in outputs.items()})
    outputs["SHA256SUMS"]="".join(r.ev.sha(data)+"  "+name+"\n" for name,data in sorted(payloads.items())).encode()
    if verify:
        for name,data in outputs.items():
            if (c.OUT/name).read_bytes()!=data:
                raise ValueError("Rebuilt export differs for "+name)
    else:
        c.OUT.mkdir(parents=True,exist_ok=True)
        for name,data in outputs.items():
            r.io_utils.atomic(c.OUT/name,data)
    print(summary["state"],len(units),"closed units",len(cases),"timing units",len(pairs),"mode pairs",summary["measured_trace_calls"],"measured trace calls",flush=True)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    build(closed=args.closed,verify=args.verify)
