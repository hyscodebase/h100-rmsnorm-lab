# Preserved CPU-only preflight — 2026-11-30 UTC

The assigned H100 host executed the Linux lifecycle probe and a read-only host inventory at 19:47:57–19:48:04 UTC. Both commands returned zero. The native 16-timing/four-qualification dataset had completed first. [Request and source hashes](request.json) · [Return codes](preflight-status.json)

The real Linux parent-death probe passed. Its worker terminated with SIGKILL after its supervisor was killed; the before-arm parent-exit case refused the actual PPID mismatch and exited 23. Both private locks were released, all children were reaped and the subreaper state was restored. The argv marker was a CPU probe, never live qualification. [Actual wait statuses](linux-lifecycle.json)

The inventory used the **existing Torch 2.7.1+cu128 / Triton 3.3.1 environment**, reading package metadata without importing Torch. It queried `nvidia-smi` for device/process snapshots and observed an empty compute-application list. No package installation, source build, extension load or GPU operator/kernel work occurred. The proposed Torch 2.14.0+cu126/vLLM v0.34.0 environment remains unqualified. Device assignment was not formally qualified by this inventory (`assigned_device_verified=false`). [Inventory](inventory.json)

`uv`, CMake, Ninja, GCC, G++ and NVCC were absent from the observed PATH; no CUDA toolkit directory was discovered. Existing `CC`/`CXX` wrapper paths were recorded and were not qualified as the required new toolchain. Scratch free space was 967.36 GiB. The shell saw 224 CPUs, while root-cgroup files reported a 32-CPU-equivalent quota and a 256 GiB memory limit. These are namespace observations; their mapping to effective task/build limits still needs verification. No build limits or dependency installation were selected by this preflight.

The ten captured JSON/stderr/archive files are byte-for-byte preserved. Every regular tar member equals its extracted file, and the Linux stdout copy equals `linux-lifecycle.json`. The artifact audit verified all request input hashes without re-running SSH, Git or the transport. Empty stderr files and decompressed tar contents showed no credential signatures or local Mac paths during pattern scan and manual review. Linux runtime paths remain as measured.

The executed transport driver contained a local Mac repository path and is retained privately outside the repository. Its SHA-256 is `baceaaf7b043292f737ea1af8b338dd3690f7bfa351063c5f7236a104b310425`. The public [transport.py](transport.py) resolves the repository from `Path.cwd()` and **was not executed for this capture or audit**. Only its syntax was parsed. [Exact redaction operations and original/public hashes](transport-redaction.json)

Verify the public preserved files offline from this directory:

```bash
shasum -a 256 -c SHA256SUMS
```

The following replay example is unexecuted. It requires a full checkout containing both pinned publications and privately configured `rmsnorm.host`/`rmsnorm.setup` plus the `traithon-h100` SSH alias. It contacts that host for another CPU-only preflight and creates a new timestamped capture:

```bash
cd /path/to/full-checkout
python3 results/current-vllm-qualification/preflight/20261130T194804Z/transport.py
```

The recorded prototype publication is `74cfaf92fc04a12b80a7bf02bdcf1f86d7f84a66`; the native publication is `f8b9d586509e809d1b8edb82cfdf5ed903b8c481`. The response archive preserves those declarations and the original measured JSON. [Raw response](transport-response.tar.gz) · [Public SHA inventory](SHA256SUMS)
