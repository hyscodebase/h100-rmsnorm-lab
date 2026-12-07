# Direct memory-counter qualification at 512 rows

Nsight Compute could list the requested GH100 metrics. The H100 host rejected access to the hardware counters when the profiled application reached the CUDA range. The second attempt returned `ERR_NVGPUCTRPERM` after attaching to Python. The archive contains zero profiled ranges and zero exported Nsight reports. The registered DRAM-read hypothesis remains untested. [Protocol](COPY_FREE_MEMORY_512.md) · [NVIDIA counter permission reference](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

| Seed | Source | Observed outcome |
| ---: | --- | --- |
| 165 | `972f023` | Nsight rejected the explicit `--profile-from-start` option before attaching to the target. |
| 165 | `321c7c5` | The CUDA-marker launch reached the profiler range, where the host returned `ERR_NVGPUCTRPERM`. |

The two attempt journals preserve wall times, outcomes and source revisions. The error extracts retain the private profiler-log SHA-256, attachment state, number of exported profiles and number of complete application traces. The whole-device observer retained 20 samples across both attempt windows, with peaks of 14% GPU activity and 125.19 W. [Archived attempts and device samples](memory-512-results)

The follow-up holds the 512-row kernels, buffers and launch counts fixed and changes the placement of residual addition and normalization in each graph. It measures the effect of producer-to-consumer distance on throughput. [Scheduling protocol](COPY_FREE_SPLIT_SCHEDULE_512.md) · [Tracking issue](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/38)

## Follow-up on 2026-12-03

The researcher relayed that host performance-counter access was confirmed. A fresh seed-165 attempt used the exact registered Python 3.12.16 / PyTorch 2.7.1+cu128 / CUDA 12.8 / Triton 3.3.1 stack, the pinned vLLM 0.10.0 wheel and extension, verified Nsight Compute 2025.1.1, and the shared `/tmp/rmsnorm-vllm-0.lock`. The first new attempt exposed a collector import-path collision before profiling; its raw logs are retained in [`follow-up-20261203/seed165-import-path-failure`](memory-512-results/follow-up-20261203/seed165-import-path-failure/ATTEMPT.md). The one-line path-precedence fix is committed on the follow-up branch.

The fresh attempt after that fix passed startup and reached the first profiler range. Nsight attached to the application but returned `ERR_NVGPUCTRPERM` while preparing that range. It exported zero reports, zero counter rows, and zero complete application traces. Thus seed 165 did not qualify, none of the four registered counters has a value, and seeds 166–168 were not run. Although host-side access had been reported as confirmed, the runtime still denied counters for this exact namespace/process. No driver or permission setting was changed. [Attempt details and raw logs](memory-512-results/follow-up-20261203/seed165-counter-permission-denied/ATTEMPT.md)

Keep issue #36 open. Resume only after the host-side counter permission is effective for this assigned namespace, then start a new seed-165 attempt under the same protocol and source/tool identity requirements.

```bash
python3 experiments/rmsnorm-residual/vllm/memory_profile_failure_report.py
```
