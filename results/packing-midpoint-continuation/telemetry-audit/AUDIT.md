# Period NVML observation-quality audit

State: **complete**; 18/18 timing units, 144/144 periods, 4612 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 144 | 4612 | 170 | 0.000261275 / 4.09866 | 4.32124 | 26 | 0.00179396 | 0.0038194 |
| A | 72 | 2270 | 92 | 0.000260525 / 3.90872 | 4.32124 | 10 | 0.00180727 | 0.00383296 |
| B | 72 | 2342 | 78 | 0.000261941 / 4.09866 | 4.00491 | 16 | 0.00178109 | 0.00380629 |
| original_20261201 | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| continuation_20261202 | 56 | 1808 | 66 | 0.000260292 / 3.73802 | 4.24396 | 12 | 0.00176902 | 0.00378081 |
| m1024-A | 36 | 1176 | 43 | 0.000261962 / 3.73802 | 4.32124 | 8 | 0.0025143 | 0.00483004 |
| m1024-B | 36 | 1212 | 38 | 0.000262111 / 3.59268 | 2.61653 | 10 | 0.00248375 | 0.00475125 |
| m2048-A | 36 | 1094 | 49 | 0.000259005 / 3.90872 | 3.92033 | 2 | 0.00104928 | 0.00276402 |
| m2048-B | 36 | 1130 | 40 | 0.000261635 / 4.09866 | 4.00491 | 6 | 0.00103626 | 0.00280462 |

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
