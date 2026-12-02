# 2048-row three-backend pilot observations

## Run status

- Study: `same-output-2048-three-backend-20261203`
- Stage: fresh pilot calibration, seed 8600
- Outcome: qualified; supervisor closed successfully
- Run interval: 2026-12-02 17:07:35–17:09:38 UTC (123.60 seconds wall time including setup, compilation, and checks)
- Conditions: 3 implementations × 3 pools, 5 R8 timing samples per condition (45 samples total)
- Registered source pin: `ea1acdbc0f8aa9778c30e30839bc3d9725c753acf70750b5c102de1d40e5d181`

## Calibration medians

Cells show CUDA-event median / wall-time median in milliseconds. These five-sample pilot medians calibrate the later held-out work count; they are not the held-out comparison results.

| Pool | Qualified C++ | 4 physical warps | 2 physical warps |
| ---: | ---: | ---: | ---: |
| 1 | 387.592 / 388.118 | 384.232 / 384.813 | 397.623 / 398.212 |
| 64 | 400.528 / 401.087 | 404.491 / 405.042 | 420.742 / 421.362 |
| 1152 | 400.502 / 401.134 | 405.203 / 405.823 | 415.075 / 415.642 |

The frozen calibration rule selected 79 replays per held-out period. The maximum projected wall duration is 33.288 seconds, below the preregistered 90-second cap. The resulting held-out design remains 18 units / 108 periods across seeds 8601–8606 and pools 1, 64, and 1152.

## Correctness and memory

- Active-pool outputs and reference outputs were bit-exact; all three backends, graph topology, source hashes, and source pointers passed.
- Across all 45 samples, normalized, residual, tail, and sentinel mismatch counts were zero. Four output buffers and all 1,152 sentinel slots were checked.
- Framework allocator at completion: 72.070 GiB allocated, 72.110 GiB allocator peak, and 5.871 GiB free. The fixed allocation and registered 4 GiB reserve were retained; no pool shrinking was used.
- A separate `nvidia-smi` spot check while the pilot process was active observed an H100 80GB at 74,982 / 81,559 MiB used, 100% GPU utilization, and 329.07 W. The exact sample timestamp was not captured. Treat this as one point-in-time observation, not a run maximum or sustained telemetry.
- Pilot calibration samples record NVML telemetry as unavailable (`No NVML collection in pilot calibration`). Held-out periods retain the preregistered one-second NVML thread sampler and its original coverage rules.

## Interpretation and next step

This pilot only chooses a bounded replay count. It does not establish a performance winner or a final implementation recommendation. Publish and merge the complete pilot evidence first, then derive and publish the exact `TIMING_PIN.json` before starting any held-out timing unit.

## Raw evidence

- Full record, including all 45 samples, validations, resource snapshots, proof bindings, and compiled artifacts: [`record.json`](record.json)
- Per-file integrity manifest: [`SHA256SUMS`](SHA256SUMS)
- The published pilot bundle contains 22 files; every entry in `SHA256SUMS` verified successfully before submission.
