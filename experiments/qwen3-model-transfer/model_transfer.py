"""Paired BF16 Qwen3 experiment on the released vLLM 0.10.0 engine."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time


REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
CASES = {"prefill512": (1, 512, 32), "batch512": (4, 128, 32),
         "prefill2048": (1, 2048, 32), "decode": (16, 64, 96),
         "decode256": (256, 8, 32), "decode256-phase": (256, 8, 32)}
TIMING_SEEDS = (4601, 4602, 4603)
PHASE_SEEDS = (4701, 4702, 4703)
TIMING_REPEATS = 8
EPSILON = 1e-6
ROOT = Path(__file__).resolve().parent


def atomic_record(path, data):
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def deadline(cutoff):
    if time.time() >= cutoff:
        raise TimeoutError("Experiment cutoff reached")


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def prompts(count, length, seed):
    rng = random.Random(seed)
    # Ordinary token IDs, with no special/EOS ID present in this range.
    return [{"prompt_token_ids": [rng.randrange(100, 50_000) for _ in range(length)]}
            for _ in range(count)]


class NormDispatcher:
    def __init__(self, torch, original, candidate):
        self.torch = torch
        self.original = original
        self.candidate = candidate
        self.mode = "stock"
        self.reset()

    def reset(self):
        self.call_shapes = Counter()
        self.candidate_calls = 0
        self.checked = 0
        self.mismatches = Counter()

    def eligible(self, x, residual, weight, eps):
        if not (x.ndim == 2 and x.shape[1] == 4096 and 256 <= x.shape[0] <= 2048
                and residual.shape == x.shape and weight.shape == (4096,)
                and x.dtype == residual.dtype == weight.dtype == self.torch.bfloat16
                and float(eps) == EPSILON
                and x.is_cuda and x.device == residual.device == weight.device):
            return False
        return all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, residual, weight)) \
            and len({x.untyped_storage().data_ptr(), residual.untyped_storage().data_ptr(),
                     weight.untyped_storage().data_ptr()}) == 3

    def __call__(self, x, residual, weight, epsilon):
        torch = self.torch
        valid = self.eligible(x, residual, weight, epsilon)
        shape = str(tuple(x.shape))
        self.call_shapes[(shape, valid)] += 1
        if valid and (self.mode == "candidate" or (self.mode == "prefill_only" and x.shape[0] == 2048)):
            self.candidate_calls += 1
            self.candidate(x, residual, weight)
            return None
        if valid and self.mode == "shadow":
            trial_x, trial_r = x.clone(), residual.clone()
            self.candidate(trial_x, trial_r, weight)
            output = self.original(x, residual, weight, epsilon)
            self.checked += 1
            for key, actual, expected in (("activation", trial_x, x), ("residual", trial_r, residual)):
                self.mismatches[key] += (actual.view(torch.int16) != expected.view(torch.int16)).sum().item()
            return output
        return self.original(x, residual, weight, epsilon)

    def telemetry(self):
        return {"shape_counts": [{"shape": shape, "eligible": valid, "calls": count}
                                 for (shape, valid), count in sorted(self.call_shapes.items())],
                "candidate_calls": self.candidate_calls, "checked_calls": self.checked,
                "bit_mismatches": dict(self.mismatches)}


def run_generation(torch, engine, sampler, dispatcher, inputs, mode, cutoff):
    deadline(cutoff)
    dispatcher.mode = mode
    dispatcher.reset()
    torch.cuda.synchronize()
    started_utc = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    generated = engine.generate(inputs, sampler, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    finished_utc = datetime.now(timezone.utc).isoformat()
    outputs = [list(request.outputs[0].token_ids) for request in generated]
    if len(outputs) != len(inputs):
        raise RuntimeError("Incomplete output count")
    metrics = []
    for request in generated:
        m = getattr(request, "metrics", None)
        if m and m.first_token_time and m.finished_time and m.arrival_time:
            metrics.append({"ttft_s": m.first_token_time - m.arrival_time,
                            "end_to_end_s": m.finished_time - m.arrival_time})
    return {"mode": mode, "wall_s": elapsed, "started_utc": started_utc, "finished_utc": finished_utc,
            "output_tokens": sum(map(len, outputs)),
            "tokens_per_s": sum(map(len, outputs)) / elapsed, "output_hash": digest(outputs),
            "request_metrics": metrics, **dispatcher.telemetry()}


def has_registered_calls(case, shadow):
    if shadow["checked_calls"] == 0:
        return False
    if case in {"decode256", "decode256-phase"}:
        eligible = {x["shape"] for x in shadow["shape_counts"] if x["eligible"]}
        return {"(256, 4096)", "(2048, 4096)"}.issubset(eligible)
    return True


def registered_seeds(case):
    return PHASE_SEEDS if case == "decode256-phase" else TIMING_SEEDS


def timing_order(case, seed):
    if case == "decode256-phase":
        arms = ("stock", "prefill_only", "candidate")
        index = PHASE_SEEDS.index(seed)
        ordered = arms[index:] + arms[:index]
        return ordered + ordered[::-1]
    return (("candidate", "stock", "stock", "candidate") if seed % 2 == 0
            else ("stock", "candidate", "candidate", "stock"))


def expected_calls(shadow, mode):
    if mode == "candidate":
        return shadow["checked_calls"]
    if mode == "prefill_only":
        return sum(x["calls"] for x in shadow["shape_counts"] if x["eligible"] and x["shape"] == "(2048, 4096)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.model.parent / "download.complete").read_text().strip() != REVISION:
        raise ValueError("Missing matching model download receipt")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    deadline(args.cutoff)

    setup = {"VLLM_USE_V1": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
             "VLLM_NO_USAGE_STATS": "1", "TOKENIZERS_PARALLELISM": "false"}
    os.environ.update(setup)
    sys.path.insert(0, str(ROOT.parent / "rmsnorm-residual" / "vllm"))
    sys.path.insert(0, str(ROOT.parent / "current-vllm-qualification"))
    from gpu_lock import acquire
    lock = acquire()
    lock.retain_until_process_exit()
    import torch
    import vllm
    from vllm import LLM, SamplingParams, _custom_ops
    from shuffle_kernel import fused_shuffle

    if vllm.__version__ != "0.10.0" or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Unexpected vLLM version or GPU")
    count, length, tokens = CASES[args.case]
    inputs = prompts(count, length, args.seed)
    sample = SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True, detokenize=False)
    opts = {"dtype": "bfloat16", "enforce_eager": True, "enable_prefix_caching": False,
            "max_model_len": 2304, "max_num_batched_tokens": 4096, "max_num_seqs": max(32, count),
            "gpu_memory_utilization": 0.65, "disable_log_stats": True}
    record = {"schema": 1, "case": args.case, "seed": args.seed, "model_revision": REVISION,
              "started_utc": datetime.now(timezone.utc).isoformat(), "inputs_hash": digest(inputs),
              "num_prompts": count, "prompt_length": length, "output_length": tokens,
              "vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "options": opts, "env": setup, "runs": []}

    dispatcher = NormDispatcher(torch, _custom_ops.fused_add_rms_norm, fused_shuffle)
    _custom_ops.fused_add_rms_norm = dispatcher
    engine = LLM(model=str(args.model), **opts)
    if args.qualification is None:
        stock = run_generation(torch, engine, sample, dispatcher, inputs, "stock", args.cutoff)
        shadow = run_generation(torch, engine, sample, dispatcher, inputs, "shadow", args.cutoff)
        record["runs"].extend((stock, shadow))
        valid = (has_registered_calls(args.case, shadow) and not any(shadow["bit_mismatches"].values())
                 and stock["output_hash"] == shadow["output_hash"])
        if valid:
            modes = ("prefill_only", "candidate") if args.case == "decode256-phase" else ("candidate",)
            for mode in modes:
                candidate = run_generation(torch, engine, sample, dispatcher, inputs, mode, args.cutoff)
                record["runs"].append(candidate)
                valid &= (candidate["candidate_calls"] == expected_calls(shadow, mode)
                          and candidate["output_hash"] == stock["output_hash"])
        record["status"] = "qualification_passed" if valid else "qualification_rejected"
    else:
        qual = json.loads(args.qualification.read_text())
        if not (qual["status"] == "qualification_passed" and qual["case"] == args.case
                and qual["model_revision"] == REVISION and args.seed in registered_seeds(args.case)
                and qual["seed"] != args.seed and qual["options"] == opts):
            raise ValueError("No matching qualification for timing")
        # Check the exact timing inputs too. This shadow pass is excluded from timing.
        shadow = run_generation(torch, engine, sample, dispatcher, inputs, "shadow", args.cutoff)
        record["shadow"] = shadow
        valid = has_registered_calls(args.case, shadow) and not any(shadow["bit_mismatches"].values())
        if valid:
            modes = timing_order(args.case, args.seed)
            warm_inputs = prompts(count, length, args.seed + 100_000)
            for mode in dict.fromkeys(modes):
                run_generation(torch, engine, sample, dispatcher, warm_inputs, mode, args.cutoff)
            for period, mode in enumerate(modes):
                for repeat in range(TIMING_REPEATS):
                    entry = run_generation(torch, engine, sample, dispatcher, inputs, mode, args.cutoff)
                    record["runs"].append({"period": period, "repeat": repeat, **entry})
            valid = all(run["output_hash"] == shadow["output_hash"]
                        and run["output_tokens"] == count * tokens
                        and run["candidate_calls"] == expected_calls(shadow, run["mode"])
                        for run in record["runs"])
        record["status"] = "measured" if valid else "timing_rejected"
        if valid:
            periods = []
            for period, mode in enumerate(modes):
                runs = [run for run in record["runs"] if run["period"] == period]
                rate = sum(r["output_tokens"] for r in runs) / sum(r["wall_s"] for r in runs)
                periods.append({"mode": mode, "period": period, "tokens_per_s": rate})
            record["periods"] = periods
            rates = {mode: statistics.median(p["tokens_per_s"] for p in periods if p["mode"] == mode)
                     for mode in dict.fromkeys(modes)}
            record["throughput_gain"] = rates["candidate"] / rates["stock"] - 1.0
            if "prefill_only" in rates:
                record["prefill_only_gain"] = rates["prefill_only"] / rates["stock"] - 1.0
                record["decode_increment_gain"] = rates["candidate"] / rates["prefill_only"] - 1.0
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_record(args.output, record)
    print(json.dumps({k: record[k] for k in ("status", "case", "seed")}), flush=True)


if __name__ == "__main__":
    main()
