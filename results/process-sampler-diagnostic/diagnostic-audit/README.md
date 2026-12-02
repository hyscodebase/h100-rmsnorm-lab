# Thread/process diagnostic inventory

State: **complete**; 18/18 closed units, 72/72 periods, 5688 R8 bursts.

| Method | Periods | Original coverage passes | Lifecycle passes | Strict passes | Internal gaps >1.5s | Query-end overruns | Valid points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same_process_thread | 36 | 11 | 36 | 9 | 32 | 5 | 1092 |
| independent_process | 36 | 13 | 36 | 12 | 38 | 8 | 1100 |

Post-hoc descriptive inventory; all admitted periods/bursts retained. No threshold tuning, outlier exclusion, population CI, isolated hardware/API mechanism, total CPU-saving or energy claim.

Replay parent CPU excludes independent-process B. Sampler owning-process CPU in thread A includes other parent threads. Whole owning-process-at-close counters remain in raw records; neither those nor these sums yield isolated sampler costs.

Finite present recorded values with missing counts; no zero fill, interpolation or time-weighted/whole-session utilization. NVML memory differs from Torch allocator totals. Point power is not energy.

Host monotonic envelopes minus CUDA events span different clocks and bookkeeping. Serial bursts are not independent experimental units.

All 18 paired wall/event rates remain in primary.csv. This table describes observed coverage; the frozen all36-process-period and all18-pair operational criterion remains authoritative.
