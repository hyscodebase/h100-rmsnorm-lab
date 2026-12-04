"""Fetch only the pinned public Mistral HF shards needed by vLLM."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import HfApi, snapshot_download


MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
FILES = (
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    root = args.cache
    root.mkdir(parents=True, exist_ok=True)
    model = root / "mistral-7b-instruct"
    started = time.time()
    metadata = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True, token=False)
    if metadata.sha != REVISION or metadata.gated or metadata.private:
        raise RuntimeError("The expected public model revision is unavailable.")
    remote = {item.rfilename: item for item in metadata.siblings}
    snapshot_download(repo_id=MODEL, revision=REVISION, allow_patterns=FILES,
                      local_dir=model, max_workers=2, token=False)
    records = {}
    for name in FILES:
        source = remote[name]
        path = model / name
        with path.open("rb") as handle:
            fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        if path.stat().st_size != source.size or (source.lfs and fingerprint != source.lfs.sha256):
            raise RuntimeError(f"Downloaded file differs from upstream metadata: {name}")
        records[name] = {"size": source.size, "sha256": fingerprint}
    cfg = json.loads((model / "config.json").read_text())
    if (cfg["model_type"], cfg["hidden_size"], cfg["rms_norm_eps"]) != ("mistral", 4096, 1e-5):
        raise RuntimeError("The pinned model does not match the expected RMSNorm contract.")
    document = {"model": MODEL, "revision": REVISION, "files": records,
                "started_epoch": started, "finished_epoch": time.time()}
    (root / "model-manifest.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    marker = root / "download.pending"
    marker.write_text(REVISION + "\n")
    marker.replace(root / "download.complete")


if __name__ == "__main__":
    main()
