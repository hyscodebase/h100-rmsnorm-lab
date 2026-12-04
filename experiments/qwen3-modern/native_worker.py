"""Time the original vLLM C provider without changing the provider or its call path."""

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import transfer_worker as transfer
import worker


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", required=True, choices=("native",))
    parser.add_argument("--spec", required=True)
    parser.add_argument("--seed", type=int, required=True)
    for name in ("model", "dataset", "result", "stop"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--schedule-hash", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--model-id", choices=transfer.MODELS)
    parser.add_argument("--model-revision")
    parser.add_argument("--dataset-sha256", choices=(transfer.DOLLY_SHA256,), default=transfer.DOLLY_SHA256)
    return parser.parse_args()


def prepare_inputs(args, spec):
    model_id = args.model_id or spec.get("model_id", transfer.QWEN)
    revision, _, epsilon, fixture_file = profile = transfer.MODELS[model_id]
    args.model_id = model_id
    args.model_revision = args.model_revision or revision
    config_path = transfer.model_config(args, profile)
    metadata = dict(model_id=model_id, model_revision=revision, rms_epsilon=epsilon,
                    model_config_sha256=transfer.sha256(config_path),
                    fixture_source_sha256=transfer.sha256(worker.HERE / fixture_file))
    seeds = [args.seed, args.seed + 10_000_000]
    if "model_id" not in spec:
        if model_id != transfer.QWEN:
            raise ValueError("The single-model workload requires the registered Qwen3 model")
        return [worker.input_tokens(spec, s, args.model, args.dataset) for s in seeds], metadata
    if ((spec["model_id"], spec["model_revision"], spec["rms_epsilon"]) != (model_id, revision, epsilon)
            or spec["workload"] != "dolly" or spec["text_chars"] != 160
            or spec["dataset_sha256"] != args.dataset_sha256
            or transfer.sha256(args.dataset) != args.dataset_sha256):
        raise ValueError("Transfer specification or corpus differs from the frozen registration")
    from transformers import AutoTokenizer
    rows = args.dataset.read_text(encoding="utf-8").splitlines()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    batches = []
    for seed in seeds:
        indices, texts = transfer.shared_text(rows, seed, spec["requests"], spec["text_chars"])
        batches.append(transfer.tokenized_text(texts, tokenizer, spec))
        if seed == args.seed:
            metadata.update(dataset="databricks/databricks-dolly-15k", dataset_revision=transfer.DOLLY_REVISION,
                            dataset_sha256=args.dataset_sha256, text_chars=spec["text_chars"],
                            dolly_row_indices_sha256=worker.digest(indices), text_hash=worker.digest(texts))
    return batches, metadata


@contextmanager
def observe_native(original, packet, eligible, is_capturing):
    """Observe the CPython CALL instruction in the shipped function, only outside timing."""
    monitor = sys.monitoring
    tool = next((i for i in range(6) if monitor.get_tool(i) is None), None)
    if tool is None:
        raise RuntimeError("No free CPython monitoring slot for the untimed native route check")
    counts = dict(native_fused_c_calls=0, eligible_native_calls=0, captured_eligible_native_calls=0)

    def observe(code, offset, callee, first_argument):
        if callee is not packet:
            return
        counts["native_fused_c_calls"] += 1
        values = sys._getframe(1).f_locals
        if eligible(values["x"], values["x_residual"], values["weight"],
                    values["epsilon"], values.get("variance_size")):
            counts["eligible_native_calls"] += 1
            if is_capturing():
                counts["captured_eligible_native_calls"] += 1

    monitor.use_tool_id(tool, "H100 native route validation")
    try:
        monitor.register_callback(tool, monitor.events.CALL, observe)
        monitor.set_local_events(tool, original.__code__, monitor.events.CALL)
        yield counts
    finally:
        monitor.set_local_events(tool, original.__code__, 0)
        monitor.register_callback(tool, monitor.events.CALL, None)
        monitor.free_tool_id(tool)


def main():
    args = parse_args()
    spec = json.loads(args.spec)
    worker.ensure_active(args)
    if args.result.exists():
        raise FileExistsError(args.result)
    if (spec["lane"] not in ("eager", "graph") or spec["target"] != "decode"
            or not 256 <= spec["requests"] <= 2048 or spec["output"] < 2 or spec["repeats"] < 1):
        raise ValueError("Expected a registered eager or Graph decode workload")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      TOKENIZERS_PARALLELISM="false", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_BATCH_INVARIANT="0", VLLM_USE_FLASHINFER_SAMPLER="0")
    from gpu_lock import acquire
    acquire().retain_until_process_exit()
    import torch
    import vllm
    import vllm.kernels
    from vllm import ir, LLM, SamplingParams

    if (vllm.__version__.split("+")[0] != worker.VERSION or torch.cuda.device_count() != 1
            or "H100" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Expected the registered vLLM 0.34.0 H100 runtime")
    (inputs, warm), metadata = prepare_inputs(args, spec)
    n, out = spec["requests"], spec["output"]
    graph = spec["lane"] == "graph"
    options = worker.model_options(spec)
    sampler = SamplingParams(temperature=0.0, max_tokens=out, ignore_eos=True, detokenize=False)
    provider = ir.ops.fused_add_rms_norm.impls["vllm_c"]
    original = provider.impl_fn
    packet = torch.ops._C.fused_add_rms_norm
    if (not provider.inplace or not provider.supported or getattr(original, "_rmsnorm_lab_dispatch", False)
            or original.__module__ != "vllm.kernels.vllm_c" or original.__name__ != "fused_add_rms_norm"
            or not torch._C._dispatch_has_kernel_for_dispatch_key("_C::fused_add_rms_norm", "CUDA")):
        raise RuntimeError("Expected the original wheel provider and registered fused CUDA operator")
    # Reuse fixture generation and eligibility tests as standalone methods. Never install this object.
    if args.model_id == transfer.MISTRAL:
        from transfer_patch import TransferDispatch as Fixture
    else:
        from modern_patch import Dispatch as Fixture
    fixtures = Fixture(original, "stock", n, spec["target"])
    checks = {}
    identity = dict(module=original.__module__, qualname=original.__qualname__,
                    source_sha256=hashlib.sha256(inspect.getsource(original).encode()).hexdigest(),
                    provider_file_sha256=transfer.sha256(Path(inspect.getfile(original))),
                    instrumentation="sys.monitoring.CALL", checkpoints=checks)
    record = dict(schema=1, **metadata, spec=spec, seed=args.seed, arm=args.arm, started_utc=worker.utc(),
                  input_hash=worker.digest(inputs), prompt_lengths=[len(x["prompt_token_ids"]) for x in inputs],
                  options=options, flashinfer_sampler=False, periods=[], vllm=vllm.__version__,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), schedule_hash=args.schedule_hash,
                  source_id=args.source_id, worker_sha256=transfer.sha256(Path(__file__)),
                  shared_worker_sha256=transfer.sha256(worker.HERE / "worker.py"), native_provider=identity)

    def checkpoint(name):
        current = ir.ops.fused_add_rms_norm.impls["vllm_c"]
        checks[name] = current is provider and current.impl_fn is original and torch.ops._C.fused_add_rms_norm is packet
        if not checks[name]:
            raise RuntimeError(f"Native provider or operator identity changed at {name}")

    def finish(status, reason=None):
        record.update(status=status, finished_utc=worker.utc())
        if reason:
            record["reason"] = reason
        worker.atomic_record(args.result, record)

    def evidence():
        return observe_native(original, packet, fixtures.eligible, torch.cuda.is_current_stream_capturing)

    record["qualification"] = fixtures.qualify(args.seed)
    if not record["qualification"]["passed"]:
        return finish("numerical_rejection", "BF16 qualification failed")
    checkpoint("before_engine")
    with evidence() as capture:
        engine = LLM(model=str(args.model), **options)
    record["capture"] = capture
    checkpoint("after_engine")
    record["effective_config"] = effective = worker.effective_config(engine)
    if (effective["compilation_mode"] != "NONE" or effective["enforce_eager"] == graph
            or effective["cudagraph_mode"] != ("FULL_DECODE_ONLY" if graph else "NONE")
            or effective["fused_add_rms_norm_priority"][:1] != ["vllm_c"]
            or ("attention_backend" in spec and effective["attention_backend"] != spec["attention_backend"])):
        return finish("configuration_rejection", "Execution settings differ from registration")
    if graph and capture["captured_eligible_native_calls"] < 1:
        return finish("no_eligible_calls", "No eligible original CUDA operator call witnessed during capture")

    def run(source):
        return worker.generation(torch, engine, sampler, source, args.arm, args)

    def validate():
        with evidence() as calls, worker.observe_replay(torch) as (replays, descriptors):
            trial = run(inputs)
        trial.update(calls, replays=replays.get("replays", 0), matching_replays=descriptors.get((n, n, 1), 0),
                     replay_descriptors=[dict(tokens=t, requests=r, uniform_tokens=u, calls=count)
                                         for (t, r, u), count in descriptors.items()])
        return trial

    def passed(trial):
        if trial["output_lengths"] != [out] * n:
            return False
        if graph:
            return trial["matching_replays"] == trial["replays"] == out - 1
        return trial["replays"] == 0 and trial["eligible_native_calls"] > 0

    run(warm)
    record["before"] = before = validate()
    if not passed(before):
        return finish("no_eligible_calls", "Pre-timing validation failed")
    checkpoint("before_timing")
    runs = []
    period = dict(index=0, arm=args.arm, runs=runs)
    record["periods"].append(period)
    for _ in range(spec["repeats"]):
        timing = run(inputs)
        runs.append(timing)
        if timing["output_hash"] != before["output_hash"] or timing["output_lengths"] != [out] * n:
            return finish("timing_rejection", "Timed generation changed output")
    checkpoint("after_timing")
    period["output_tokens_per_s"] = n * out * len(runs) / sum(t["wall_s"] for t in runs)
    record["status"] = "partial"
    worker.atomic_record(args.result.with_suffix(".progress.json"), record)
    record["after"] = after = validate()
    checkpoint("after_validation")
    if not passed(after) or after["output_hash"] != before["output_hash"]:
        return finish("timing_rejection", "Post-timing validation failed")
    record["output_hash"] = after["output_hash"]
    finish("measured")


if __name__ == "__main__":
    main()
