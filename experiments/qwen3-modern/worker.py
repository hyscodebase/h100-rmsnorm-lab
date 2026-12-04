"""Run one arm of a same-input Qwen3-8B comparison on vLLM 0.34.0."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for folder in ("qwen3-model-transfer", "current-vllm-qualification"):
    sys.path.insert(0, str(HERE.parent / folder))

from model_transfer import REVISION, atomic_record, deadline, digest, prompts


VERSION = "0.34.0"


def utc():
    return datetime.now(timezone.utc).isoformat()


def input_tokens(spec, seed, model, dataset):
    n, length = spec["requests"], spec["prompt"]
    if spec["workload"] == "token":
        return prompts(n, length, seed)
    if spec["workload"] != "dolly":
        raise ValueError(f"unsupported workload {spec['workload']}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    rows = dataset.read_text().splitlines()
    inputs = []
    for index in random.Random(seed).sample(range(len(rows)), n):
        row = json.loads(rows[index])
        message = row["instruction"]
        if row.get("context"):
            message += "\n" + row["context"]
        tokens = tokenizer.encode(message, add_special_tokens=False)
        inputs.append({"prompt_token_ids": tokens[:length] or [100]})
    return inputs


def ensure_active(args):
    deadline(args.cutoff)
    if args.stop.exists():
        raise InterruptedError("pause marker")


def model_options(spec):
    n, length, out = (spec[x] for x in ("requests", "prompt", "output"))
    graph = spec["lane"] == "graph"
    return {
        "dtype": "bfloat16",
        "max_model_len": max(1024, length + out + 128),
        "max_num_batched_tokens": max(4096, n * length),
        "max_num_seqs": max(32, n),
        "gpu_memory_utilization": 0.78,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "disable_log_stats": True,
        "enforce_eager": not graph,
        "compilation_config": {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY" if graph else "NONE",
            **({"cudagraph_capture_sizes": [n], "max_cudagraph_capture_size": n}
               if graph else {}),
        },
        "kernel_config": {"ir_op_priority": {"fused_add_rms_norm": ["vllm_c", "native"]}},
        **({"attention_backend": spec["attention_backend"]} if "attention_backend" in spec else {}),
    }


def effective_config(engine):
    effective = engine.llm_engine.vllm_config
    compilation = effective.compilation_config
    priority = effective.kernel_config.ir_op_priority
    return {
        "enforce_eager": effective.model_config.enforce_eager,
        "compilation_mode": compilation.mode.name,
        "cudagraph_mode": compilation.cudagraph_mode.name,
        "cudagraph_capture_sizes": compilation.cudagraph_capture_sizes,
        "fused_add_rms_norm_priority": list(priority.fused_add_rms_norm),
        "max_num_seqs": effective.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": effective.scheduler_config.max_num_batched_tokens,
        "chunked_prefill": effective.scheduler_config.enable_chunked_prefill,
        "attention_backend": getattr(effective.attention_config.backend, "name", None),
    }


@contextmanager
def observe_replay(torch):
    """Count actual graph replay calls only in the untimed correctness runs."""
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    original = torch.cuda.CUDAGraph.replay
    original_fullgraph = CudaGraphManager.run_fullgraph
    evidence = Counter()
    descriptors = Counter()

    def replay(graph, *args, **kwargs):
        result = original(graph, *args, **kwargs)
        evidence["replays"] += 1
        return result

    def run_fullgraph(manager, descriptor):
        result = original_fullgraph(manager, descriptor)
        key = (descriptor.num_tokens, descriptor.num_reqs, descriptor.uniform_token_count)
        descriptors[key] += 1
        return result

    with (patch.object(torch.cuda.CUDAGraph, "replay", replay),
          patch.object(CudaGraphManager, "run_fullgraph", run_fullgraph)):
        yield evidence, descriptors


def latency_summary(results):
    samples = {"ttft": [], "request": [], "tpot": []}
    for result in results:
        metrics = getattr(result, "metrics", None)
        if metrics is None:
            continue
        arrival = getattr(metrics, "arrival_time", None)
        first = getattr(metrics, "first_token_time", None)
        finished = getattr(metrics, "finished_time", None)
        first_latency = getattr(metrics, "first_token_latency", None)
        if first_latency is not None and first_latency > 0:
            samples["ttft"].append(first_latency)
        elif arrival and first and first >= arrival:
            samples["ttft"].append(first - arrival)
        if arrival and finished and finished >= arrival:
            samples["request"].append(finished - arrival)
        start = getattr(metrics, "first_token_ts", None) or first
        end = getattr(metrics, "last_token_ts", None) or finished
        generated = len(result.outputs[0].token_ids)
        if start and end and end >= start and generated > 1:
            samples["tpot"].append((end - start) / (generated - 1))
    quantiles = {}
    for name, values in samples.items():
        if values:
            data = sorted(values)
            quantiles[name] = [data[min(len(data) - 1, int(len(data) * p))]
                               for p in (0.50, 0.95, 0.99)]
    return {"latencies": quantiles, "latency_samples": {k: len(v) for k, v in samples.items()}}


def generation(torch, engine, sampler, inputs, arm, args):
    ensure_active(args)
    torch.cuda.synchronize()
    started = utc()
    start = time.perf_counter()
    results = engine.generate(inputs, sampler, use_tqdm=False)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - start
    finished = utc()
    output = [list(x.outputs[0].token_ids) for x in results]
    return {
        "arm": arm,
        "started_utc": started,
        "finished_utc": finished,
        "wall_s": wall_s,
        "output_hash": digest(output),
        "output_lengths": [len(x) for x in output],
        **latency_summary(results),
    }


def parse_args():
    cli = argparse.ArgumentParser()
    cli.add_argument("--spec", required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--arm", required=True, choices=("stock", "candidate"))
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--result", type=Path, required=True)
    cli.add_argument("--cutoff", type=float, required=True)
    cli.add_argument("--stop", type=Path, required=True)
    cli.add_argument("--schedule-hash", required=True)
    cli.add_argument("--source-id", required=True)
    return cli.parse_args()


def main():
    args = parse_args()
    spec = json.loads(args.spec)
    ensure_active(args)
    if args.result.exists():
        raise FileExistsError(args.result)
    if (spec["lane"] not in ("eager", "graph") or spec["target"] != "decode"
            or spec["output"] < 2 or spec["repeats"] < 1):
        raise ValueError("registered comparison requires a decode target and eager or graph execution")
    if (args.model.parent / "download.complete").read_text().strip() != REVISION:
        raise RuntimeError("unexpected Qwen3-8B checkpoint revision")

    os.environ.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_BATCH_INVARIANT": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
    from gpu_lock import acquire
    acquire().retain_until_process_exit()

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from modern_patch import install

    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("expected one visible H100")
    if vllm.__version__.split("+")[0] != VERSION:
        raise RuntimeError(f"expected vLLM {VERSION}, found {vllm.__version__}")

    n, out = spec["requests"], spec["output"]
    graph = spec["lane"] == "graph"
    inputs = input_tokens(spec, args.seed, args.model, args.dataset)
    warm = input_tokens(spec, args.seed + 10_000_000, args.model, args.dataset)
    options = model_options(spec)
    sample = SamplingParams(temperature=0.0, max_tokens=out, ignore_eos=True, detokenize=False)
    dispatcher = install(args.arm, n, spec["target"])
    record = {
        "schema": 1,
        "model_revision": REVISION,
        "spec": spec,
        "input_hash": digest(inputs),
        "prompt_lengths": [len(x["prompt_token_ids"]) for x in inputs],
        "seed": args.seed,
        "arm": args.arm,
        "started_utc": utc(),
        "options": options,
        "flashinfer_sampler": False,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "periods": [],
        "schedule_hash": args.schedule_hash,
        "source_id": args.source_id,
        "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "patch_sha256": hashlib.sha256(HERE.joinpath("modern_patch.py").read_bytes()).hexdigest(),
    }

    def finish(status, reason=None):
        record.update(status=status, finished_utc=utc())
        if reason is not None:
            record["reason"] = reason
        atomic_record(args.result, record)

    record["qualification"] = dispatcher.qualify(args.seed)
    if not record["qualification"]["passed"]:
        return finish("numerical_rejection", "candidate and stock differ on BF16 qualification fixtures")
    dispatcher.audit_capture = graph
    engine = LLM(model=str(args.model), **options)
    dispatcher.audit_capture = False
    record["capture"] = dispatcher.telemetry()
    record["effective_config"] = effective = effective_config(engine)
    expected_graph = "FULL_DECODE_ONLY" if graph else "NONE"
    if (effective["compilation_mode"] != "NONE" or effective["cudagraph_mode"] != expected_graph
            or effective["enforce_eager"] == graph
            or effective["fused_add_rms_norm_priority"][:1] != ["vllm_c"]
            or ("attention_backend" in spec and effective["attention_backend"] != spec["attention_backend"])):
        return finish("configuration_rejection", "engine did not retain the registered execution config")

    capture_rows = record["capture"].get(f"capture_{args.arm}_rows", {})
    if graph and not (capture_rows.get(n, 0) or capture_rows.get(str(n), 0)):
        return finish("no_eligible_calls", "the registered kernel arm was not observed in capture")

    def run(source):
        return generation(torch, engine, sample, source, args.arm, args)

    def verify_generation():
        dispatcher.audit_calls = True
        dispatcher.audit_outputs = not graph and args.arm == "candidate"
        dispatcher.reset()
        with observe_replay(torch) as (replays, descriptors):
            trial = run(inputs)
        trial.update(dispatcher.telemetry())
        trial["replays"] = replays.get("replays", 0)
        trial["replay_descriptors"] = [
            {"tokens": tokens, "requests": requests, "uniform_tokens": uniform, "calls": count}
            for (tokens, requests, uniform), count in descriptors.items()
        ]
        trial["matching_replays"] = descriptors.get((n, n, 1), 0)
        dispatcher.audit_outputs = False
        dispatcher.audit_calls = False
        return trial

    def gate(generation_record):
        if generation_record["output_lengths"] != [out] * n:
            return False
        if graph:
            return generation_record["matching_replays"] == generation_record["replays"] == out - 1
        if generation_record["replays"]:
            return False
        if args.arm == "stock":
            return generation_record["eligible_stock_calls"] > 0
        return (generation_record["candidate_calls"] == generation_record["shadow_checked_calls"] > 0
                and not any(generation_record["shadow_mismatches"].values()))

    dispatcher.audit_calls = False
    run(warm)
    record["before"] = before = verify_generation()
    if not gate(before):
        if any(before["shadow_mismatches"].values()):
            return finish("numerical_rejection", "candidate and stock differ on model BF16 outputs")
        return finish("no_eligible_calls", "missing registered route, graph replay, or full output in gate")

    target = before["output_hash"]
    runs = []
    for _ in range(spec["repeats"]):
        measurement = run(inputs)
        runs.append(measurement)
        if measurement["output_hash"] != target or measurement["output_lengths"] != [out] * n:
            record["periods"].append({"index": 0, "arm": args.arm, "runs": runs})
            return finish("timing_rejection", "generation output differed during timing")
    elapsed = sum(r["wall_s"] for r in runs)
    rate = n * out * len(runs) / elapsed
    record["periods"].append({"index": 0, "arm": args.arm, "runs": runs,
                              "output_tokens_per_s": rate})
    record["status"] = "partial"
    atomic_record(args.result.with_suffix(".progress.json"), record)

    record["after"] = after = verify_generation()
    if after["output_hash"] != target or not gate(after):
        return finish("timing_rejection", "post-timing generation failed the registered gate")
    record["output_hash"] = target
    finish("measured")


if __name__ == "__main__":
    main()
