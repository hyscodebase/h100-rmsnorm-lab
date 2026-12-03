# Seed 165 counter-permission denial

This is a fresh seed-165 attempt for issue #36 after the collector import-path fix in source revision `6af65797e311b5a43358e96808550ef2f3a0fccd`. The earlier startup failure and both November attempts remain preserved separately.

- Device: NVIDIA H100 80 GB HBM3; driver 550.144.03
- Runtime: Python 3.12.16, PyTorch 2.7.1+cu128, CUDA 12.8, Triton 3.3.1
- vLLM 0.10.0 wheel SHA-256: `8ca37559d82b43b5e8c8248d2e4a1ecb51d6d4e5d517491d656df6491ed93dab`
- vLLM extension SHA-256: `0bdeda3d6ef7f1df23bcbd128f27c003dc2750475632d8d1d5658e5af15a1e74`
- Profiler: Nsight Compute 2025.1.1.0, build 35528883
- Shared lock: `/tmp/rmsnorm-vllm-0.lock` (acquired for this invocation)
- Outcome: Nsight attached, then returned `ERR_NVGPUCTRPERM` preparing the first range

The collector passed startup and reached its first `cuProfilerStart` after the registered pre-range checks and warm-up sequence. Nsight Compute then rejected performance-counter access. The outer collector exited 1; Nsight reported application error 9. No `.ncu-rep`, `counters.csv`, or completed application trace was produced. No raw value exists for any of the four counters, and the seed-165 qualification did not pass.

The researcher relayed that host access had been confirmed. This exact runtime check still shows that counter access is not effective for this process in the assigned namespace. No driver, host, or permission setting was changed. Seeds 166–168 were not run, and no further profiling should be attempted until the host-side permission is effective for this exact execution context.

Raw files are preserved under [`remote-artifacts`](remote-artifacts/). SHA-256 digests:

- `collector.stderr.log`: `cc21e3957d75ef886d55532e0cc6e9c0efe499dbbc2a0a2446d509a06fb5606d`
- `attempt-ku0a1kd_/profile.log`: `7cf53451bc1d6bfc113cb7bfc5040e61940f77e70de6be90df97c6282257ed52`

The post-attempt point snapshot was 1% utilization, 1 MiB used, 121.32 W, and 30°C. It is not a continuous resource-use measurement.
