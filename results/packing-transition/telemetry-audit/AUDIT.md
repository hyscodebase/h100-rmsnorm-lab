# Period NVML observation-quality audit

State: **collecting**; 17/18 timing units, 136/144 periods, 4336 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 136 | 4336 | 164 | 0.000262904 / 4.01424 | 4.74807 | 12 | 0.00235172 | 0.00459229 |
| A | 68 | 2114 | 87 | 0.000262635 / 4.01424 | 4.74807 | 7 | 0.0024094 | 0.00467224 |
| B | 68 | 2222 | 77 | 0.000263214 / 4.00458 | 3.98098 | 5 | 0.00229658 | 0.00451585 |
| m768-A | 34 | 1085 | 42 | 0.000263359 / 2.66398 | 3.43083 | 4 | 0.00367774 | 0.00644344 |
| m768-B | 34 | 1154 | 41 | 0.00026256 / 3.36801 | 3.98098 | 3 | 0.00347317 | 0.00613635 |
| m2048-A | 34 | 1029 | 45 | 0.000262092 / 4.01424 | 4.74807 | 3 | 0.00107879 | 0.0028141 |
| m2048-B | 34 | 1068 | 36 | 0.00026395 / 4.00458 | 3.31125 | 2 | 0.00104502 | 0.0027921 |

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
