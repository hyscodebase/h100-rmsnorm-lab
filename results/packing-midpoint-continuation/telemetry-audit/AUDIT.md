# Period NVML observation-quality audit

State: **collecting**; 17/18 timing units, 136/144 periods, 4343 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 136 | 4343 | 160 | 0.000261501 / 4.09866 | 4.32124 | 25 | 0.00180025 | 0.00382801 |
| A | 68 | 2138 | 86 | 0.000260698 / 3.90872 | 4.32124 | 9 | 0.0018137 | 0.0038469 |
| B | 68 | 2205 | 74 | 0.000262097 / 4.09866 | 4.00491 | 16 | 0.00178723 | 0.00380973 |
| original_20261201 | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| continuation_20261202 | 48 | 1539 | 56 | 0.000260563 / 3.59268 | 4.14973 | 11 | 0.00178246 | 0.00379845 |
| m1024-A | 34 | 1106 | 38 | 0.000261962 / 3.50504 | 4.32124 | 7 | 0.00252937 | 0.00486055 |
| m1024-B | 34 | 1140 | 36 | 0.000262345 / 3.59268 | 2.61653 | 10 | 0.00249405 | 0.00476569 |
| m2048-A | 34 | 1032 | 48 | 0.000259337 / 3.90872 | 3.92033 | 2 | 0.00104816 | 0.00276262 |
| m2048-B | 34 | 1065 | 38 | 0.000261916 / 4.09866 | 4.00491 | 6 | 0.00103937 | 0.00279827 |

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
