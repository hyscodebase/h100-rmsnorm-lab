"""Run the shared vLLM worker on a pinned model and common Dolly text."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import random
import sys
from types import ModuleType
from unittest.mock import patch

import worker


MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"
QWEN = "Qwen/Qwen3-8B"
MODELS = {
    MISTRAL: ("c170c708c41dac9275d15a8fff4eca08d52bab71", "mistral", 1e-5, "transfer_patch.py"),
    QWEN: (worker.REVISION, "qwen3", 1e-6, "modern_patch.py"),
}
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DOLLY_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args():
    extra = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra.add_argument("--model-id", choices=MODELS, default=MISTRAL)
    extra.add_argument("--model-revision")
    extra.add_argument("--dataset-sha256", choices=(DOLLY_SHA256,), default=DOLLY_SHA256)
    options, common = extra.parse_known_args()
    if "-h" in common or "--help" in common:
        extra.print_help()
    with patch.object(sys, "argv", [sys.argv[0], *common]):
        args = worker.parse_args()
    args.model_id = options.model_id
    args.model_revision = options.model_revision or MODELS[args.model_id][0]
    args.dataset_sha256 = options.dataset_sha256
    return args


def shared_text(rows, seed, requests, chars):
    indices = random.Random(seed).sample(range(len(rows)), requests)
    texts = []
    for index in indices:
        row = json.loads(rows[index])
        message = row["instruction"]
        if row.get("context"):
            message += "\n" + row["context"]
        texts.append(message[:chars])
    return indices, texts


def tokenized_text(texts, tokenizer, spec):
    encoded = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    limits = worker.model_options(spec)
    if (not all(encoded) or sum(map(len, encoded)) > limits["max_num_batched_tokens"]
            or max(map(len, encoded)) + spec["output"] > limits["max_model_len"]):
        raise ValueError("tokenized shared text falls outside the registered request capacity")
    return [{"prompt_token_ids": ids} for ids in encoded]


def model_config(args, profile):
    revision, model_type, epsilon, _ = profile
    if (args.model_revision != revision
            or (args.model.parent / "download.complete").read_text().strip() != revision):
        raise ValueError(f"{args.model_id} must match the registered revision {revision}")
    config_path = args.model / "config.json"
    config = json.loads(config_path.read_text())
    if (config.get("model_type"), config.get("hidden_size"), config.get("rms_norm_eps")) != (
            model_type, 4096, epsilon):
        raise ValueError("model configuration differs from the registered RMSNorm contract")
    return config_path


def mistral_install(*args, **kwargs):
    # The shared worker invokes this after acquiring and retaining its GPU lock.
    from transfer_patch import install

    return install(*args, **kwargs)


@contextmanager
def use_mistral_provider():
    name = "modern_patch"
    previous = sys.modules.get(name)
    provider = ModuleType(name)
    provider.install = mistral_install
    sys.modules[name] = provider
    try:
        yield
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous


def main():
    args = parse_args()
    worker.ensure_active(args)
    spec = json.loads(args.spec)
    chars = spec["text_chars"]
    if spec["workload"] != "dolly" or chars != 160:
        raise ValueError("the transfer schedule requires the first 160 characters of Dolly prompts")
    config_path = model_config(args, MODELS[args.model_id])
    revision, _, epsilon, patch_file = MODELS[args.model_id]
    if (spec["model_id"], spec["model_revision"], spec["rms_epsilon"]) != (
            args.model_id, revision, epsilon):
        raise ValueError("model arguments differ from the registered schedule")
    if (spec.get("dataset_sha256", args.dataset_sha256) != args.dataset_sha256
            or sha256(args.dataset) != args.dataset_sha256):
        raise ValueError("Dolly file differs from the registered dataset SHA-256")

    rows = args.dataset.read_text(encoding="utf-8").splitlines()
    indices, texts = shared_text(rows, args.seed, spec["requests"], chars)
    metadata = {
        "model_id": args.model_id,
        "model_revision": revision,
        "model_config_sha256": sha256(config_path),
        "rms_epsilon": epsilon,
        "dataset": "databricks/databricks-dolly-15k",
        "dataset_revision": DOLLY_REVISION,
        "dataset_sha256": args.dataset_sha256,
        "dolly_row_indices_sha256": worker.digest(indices),
        "text_hash": worker.digest(texts),
        "text_chars": chars,
        "worker_sha256": sha256(worker.HERE / "transfer_worker.py"),
        "patch_sha256": sha256(worker.HERE / patch_file),
        "patch_file": patch_file,
        "shared_worker_sha256": sha256(worker.HERE / "worker.py"),
        "shared_patch_sha256": sha256(worker.HERE / "modern_patch.py"),
    }

    tokenizer = None

    def input_tokens(spec, seed, model, dataset):
        nonlocal tokenizer
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        batch_texts = texts if seed == args.seed else shared_text(rows, seed, spec["requests"], chars)[1]
        return tokenized_text(batch_texts, tokenizer, spec)

    atomic_record = worker.atomic_record

    def save_record(path, result):
        atomic_record(path, {**result, **metadata})

    with ExitStack() as stack:
        stack.enter_context(patch.multiple(
            worker, parse_args=lambda: args, REVISION=revision,
            input_tokens=input_tokens, atomic_record=save_record,
        ))
        if args.model_id == MISTRAL:
            stack.enter_context(use_mistral_provider())
        worker.main()


if __name__ == "__main__":
    main()
