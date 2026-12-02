# Period NVML observation-quality audit

State: **collecting**; 12/18 timing units, 96/144 periods, 3067 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 96 | 3067 | 114 | 0.000261883 / 4.09866 | 4.32124 | 15 | 0.00179992 | 0.00381872 |
| A | 48 | 1511 | 58 | 0.000260913 / 3.90872 | 4.32124 | 3 | 0.00181814 | 0.00384298 |
| B | 48 | 1556 | 56 | 0.000262682 / 4.09866 | 4.00491 | 12 | 0.0017823 | 0.00379526 |
| original_20261201 | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| continuation_20261202 | 8 | 263 | 10 | 0.000260093 / 3.55326 | 3.42515 | 1 | 0.00169347 | 0.00354941 |
| m1024-A | 24 | 782 | 23 | 0.000261962 / 3.50504 | 4.32124 | 3 | 0.00254063 | 0.00484672 |
| m1024-B | 24 | 805 | 28 | 0.000263298 / 2.6852 | 2.60506 | 9 | 0.00248584 | 0.00474449 |
| m2048-A | 24 | 729 | 35 | 0.000259617 / 3.90872 | 3.92033 | 0 | 0.00104524 | 0.00276922 |
| m2048-B | 24 | 751 | 28 | 0.000261576 / 4.09866 | 4.00491 | 3 | 0.00103643 | 0.00278892 |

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
