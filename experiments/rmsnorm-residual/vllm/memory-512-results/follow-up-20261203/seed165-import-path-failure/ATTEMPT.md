# Seed 165 collector startup failure

This is a new, preserved attempt for issue #36. It does not replace either archived November failure.

- Source revision: `74462375505bec0ce29fe7099112d08a25802fb9`
- Device: NVIDIA H100 80 GB HBM3; driver 550.144.03
- Runtime: Python 3.12.16, PyTorch 2.7.1+cu128, CUDA 12.8, Triton 3.3.1
- Profiler: Nsight Compute 2025.1.1.0, build 35528883
- Shared lock: `/tmp/rmsnorm-vllm-0.lock` (acquired for this invocation)
- Outcome: application exit code 1 before the first registered profiler range
- Error: `AttributeError: module 'check' has no attribute 'FIXTURES'`

Nsight Compute attached to the application, but fixture setup failed in `bounded_timing.verify_fixtures` before the collector called `cuProfilerStart`. There is no `.ncu-rep`, `counters.csv`, or completed application trace. The four counters were not collected, and this attempt does not test counter permissions. The subsequent fix changes only Python import-path precedence so the residual RMSNorm fixture module is found before the repository-level `check.py`.

Raw remote files are preserved under [`remote-artifacts`](remote-artifacts/). The empty `collector.json` records that no successful result row was emitted. SHA-256 digests:

- `collector.stderr.log`: `3fc8d19c80ec68ab5965594eec64bc8e260a4abb6f3cbc50faa36368829726f7`
- `attempt-nepjg8zi/profile.log`: `cbb61e97f014343f01a3bddfb6137d29e8f51f0f11ac4a4a08def81648ddc1cb`

Pre-run GPU snapshot: 0% utilization, 1 MiB used, 121.17 W, 30°C. Post-run snapshot: 0%, 1 MiB, 121.26 W, 30°C. These are point samples, not a workload usage estimate.
