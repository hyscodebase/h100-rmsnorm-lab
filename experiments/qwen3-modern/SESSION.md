# vLLM 0.34.0 H100 experiment log

- December 3, 2026. Pinned the vLLM 0.34.0 CUDA wheel and restored execution after a FlashInfer sampler build error by using the same vLLM sampler in both arms. Confirmed stock and candidate dispatch in eager and full decode CUDA Graph.
- December 4, 2026. Finished the primary Qwen3-8B workload grid, then ran the remaining batch and input-length conditions under separate registrations. The coordinator preserved cutoff receipts during each handoff.
- December 4, 2026. Added a held-out comparison on common Dolly text using Qwen3-8B and Mistral-7B-Instruct-v0.3. Both models completed actual graph replay and same-mode token equality checks. The first 512-request repeats showed different directions across models, motivating a new seed block at 512 requests.
- December 4, 2026. A timeout in the GPU process query interrupted the 16:26 handoff. The retry used NVML to verify the assigned H100 and resumed at 16:29:41 KST under the 17:56 KST cutoff.
- December 4, 2026. Registered a continuation through 18:30 KST. It verifies the previous archive and resumes the same case and seed order after skipping completed pairs.
- December 4, 2026. Registered the final window through 20:00 KST on the same H100 with the same 128-entry order. The coordinator verifies both retained predecessor archives and excludes their completed pairs. Checked the cutoff and source digests and confirmed both detached processes on the server before the handoff.
- December 4, 2026. The final window resumed at 18:30 KST and closed at 19:59:03 KST under the 20:00 cutoff. NVML confirmed that the assigned H100 was idle after the cutoff. Reconciled archived receipts across the three 512-request windows, verified server and local archive digests, and retained the partial attempt at the boundary with the completed measurements.

## Reproduction inputs

The runner expects the pinned vLLM runtime, model revisions and Dolly input described in [PLAN.md](PLAN.md), plus an assigned H100 and a reviewed GCC toolchain. On Ubuntu 22.04, `prepare_runtime.sh ARTIFACT_DIR PYTHON_EXECUTABLE UV_EXECUTABLE CACHE_DIR` stages the specific wheel and compatibility libraries. The existing environment uses `x86_64-conda-linux-gnu-gcc` and `x86_64-conda-linux-gnu-g++` in the path supplied to `--compiler-bin`. The model downloader verifies the public Mistral shard hashes before writing its ready marker.

The coordinator writes one receipt per case, seed and mode. Run `audit_results.py RUN_ROOT` to reconstruct rates, validate the graph replay descriptors and check input and output digests. `combine_results.py RUN_ROOT ... --csv PAIRS_CSV` audits multiple windows and records the paired deltas. The private research archive holds the measured receipts, raw worker records and device samples.
