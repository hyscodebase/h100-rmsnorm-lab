# Period NVML observation-quality audit

State: **collecting**; 8/18 timing units, 64/144 periods, 1954 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 64 | 1954 | 68 | 0.000262022 / 4.40311 | 5.96554 | 6 | 0.00303238 | 0.0055908 |
| A | 32 | 969 | 30 | 0.000262896 / 4.40311 | 5.96554 | 4 | 0.00307539 | 0.00557375 |
| B | 32 | 985 | 38 | 0.000261088 / 2.72701 | 4.10142 | 2 | 0.00298982 | 0.00560768 |
| m512-A | 16 | 495 | 15 | 0.000262963 / 4.40311 | 4.47205 | 2 | 0.0050109 | 0.00828584 |
| m512-B | 16 | 500 | 19 | 0.000261874 / 2.55857 | 2.61578 | 2 | 0.00484827 | 0.00799548 |
| m2048-A | 16 | 474 | 15 | 0.000262845 / 4.24094 | 5.96554 | 2 | 0.00107096 | 0.00276508 |
| m2048-B | 16 | 485 | 19 | 0.000260412 / 2.72701 | 4.10142 | 0 | 0.00105801 | 0.00312562 |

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
- This is the paired row-size/four-physical-versus-qualified-current-C study; grid/reset/active-byte changes are joint, with no isolated hardware cause.
