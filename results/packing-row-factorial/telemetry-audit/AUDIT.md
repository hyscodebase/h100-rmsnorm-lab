# Period NVML observation-quality audit

State: **complete**; 18/18 timing units, 144/144 periods, 4580 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 144 | 4580 | 158 | 0.000260128 / 4.1368 | 4.9788 | 21 | 0.00290254 | 0.0053541 |
| A | 72 | 2202 | 78 | 0.000259991 / 4.1368 | 4.9788 | 8 | 0.00301673 | 0.00550068 |
| B | 72 | 2378 | 80 | 0.000260309 / 4.02267 | 4.37762 | 13 | 0.00279715 | 0.00521882 |
| m512-A | 36 | 1109 | 37 | 0.000260767 / 4.1368 | 4.9788 | 6 | 0.00493151 | 0.00816993 |
| m512-B | 36 | 1251 | 43 | 0.000261499 / 3.67285 | 4.37762 | 6 | 0.00439579 | 0.00742708 |
| m2048-A | 36 | 1093 | 41 | 0.000259342 / 4.01019 | 3.94361 | 2 | 0.00107026 | 0.00278727 |
| m2048-B | 36 | 1127 | 37 | 0.000258942 / 4.02267 | 3.60725 | 7 | 0.0010374 | 0.002788 |

A sample can have valid resource fields and still leave a long observation gap. The query envelope spans Python, scheduling and all included queries, so this audit does not identify NVML-call latency or the cause of a gap.

Per-period edge gaps, sample statuses, query-end overruns, optional-field counts and resource minimum/median/maximum appear in periods.csv and AUDIT.json. CPU ratios aggregate actual CPU seconds over actual measured wall seconds.

- Samples are rolling device observations, not independent or time-weighted full-session measurements.
- Only sample starts inside measured-period bounds were exported by the frozen classifier; query ends may extend beyond those bounds.
- Query envelopes include Python execution, GIL/OS scheduling and all included queries; they are not pure NVML-call latency and do not identify a cause.
- Scheduled lateness is sample start minus its intended scheduled start, not a diagnosis of GPU or host behavior.
- No interpolation, energy integration, DRAM-bandwidth estimate or whole-session utilization claim is made.
- Capture, validation, setup and between-unit gaps are outside sampled periods; missing samples do not establish GPU idleness.
- Resource summaries use each finite present field and state its count; absent/partial values are never filled with zero.
- Calling-thread CPU covers the replay loop and inter-burst bookkeeping. Process CPU also includes other process threads and can exceed wall time.
- Frozen scientific eligibility and coverage decisions remain unchanged; this is a descriptive sensor-quality audit.
- This is the paired row-size/four-versus-two packing study; grid/reset/active-byte changes are joint, with no isolated hardware cause.
