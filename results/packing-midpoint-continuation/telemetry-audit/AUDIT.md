# Period NVML observation-quality audit

State: **collecting**; 16/18 timing units, 128/144 periods, 4107 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 128 | 4107 | 151 | 0.000261387 / 4.09866 | 4.32124 | 23 | 0.00179189 | 0.00381347 |
| A | 64 | 2023 | 81 | 0.000260717 / 3.90872 | 4.32124 | 8 | 0.00180658 | 0.00383895 |
| B | 64 | 2084 | 70 | 0.000261988 / 4.09866 | 4.00491 | 15 | 0.00177767 | 0.00378881 |
| original_20261201 | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| continuation_20261202 | 40 | 1303 | 47 | 0.000260147 / 3.59268 | 4.14973 | 9 | 0.00175289 | 0.00374726 |
| m1024-A | 32 | 1050 | 35 | 0.000261776 / 3.50504 | 4.32124 | 6 | 0.00251518 | 0.0048446 |
| m1024-B | 32 | 1080 | 35 | 0.00026227 / 3.59268 | 2.61653 | 10 | 0.00247819 | 0.00473635 |
| m2048-A | 32 | 973 | 46 | 0.000259577 / 3.90872 | 3.92033 | 2 | 0.00104426 | 0.00275705 |
| m2048-B | 32 | 1004 | 35 | 0.000261589 / 4.09866 | 4.00491 | 5 | 0.0010326 | 0.00278101 |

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
