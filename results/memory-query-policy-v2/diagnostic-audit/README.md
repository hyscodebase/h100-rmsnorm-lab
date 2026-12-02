# Full/omitted-memory query policy inventory

State: **collecting**; 15/18 closed units, 60/72 periods, 4740 R8 bursts.

| Profile | Periods | Original full-field passes | Lifecycle passes | Original strict passes | Internal gaps >1.5s | Query-end overruns | Valid profile points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_scalar | 30 | 10 | 30 | 8 | 26 | 4 | 906 |
| omit_memory_info | 30 | 0 | 30 | 0 | 0 | 0 | 920 |

Post-hoc descriptive inventory; all admitted periods/bursts retained. No threshold tuning, outlier exclusion, population CI, isolated hardware/API mechanism, total CPU-saving or energy claim.

Both replay parent counters exclude their separate reader processes. Reader-loop and whole-owning-process-at-close counters remain separate; these do not establish total sampler/driver CPU costs or energy savings.

Finite present recorded values with missing counts; no zero fill, interpolation or time-weighted/whole-session utilization. NVML memory differs from Torch allocator totals. Point power is not energy.

Host monotonic envelopes minus CUDA events span different clocks and bookkeeping. Serial bursts are not independent experimental units.

All 18 paired wall/event rates remain in primary.csv. The table preserves original full-memory decisions, which cannot pass omission B. Common three-field start/operational counts are separately retained per period and group in inventory.json/periods.csv; the narrower all36 B common-field and all18 paired-rate criterion remains authoritative. Omitted memory is explicit null, not zero-filled or cached.
