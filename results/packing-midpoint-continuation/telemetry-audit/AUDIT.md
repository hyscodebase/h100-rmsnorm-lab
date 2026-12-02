# Period NVML observation-quality audit

State: **collecting**; 11/18 timing units, 88/144 periods, 2804 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| A | 44 | 1379 | 53 | 0.000261067 / 3.90872 | 4.32124 | 3 | 0.00182512 | 0.00386238 |
| B | 44 | 1425 | 51 | 0.000262771 / 4.09866 | 4.00491 | 11 | 0.00179538 | 0.00382665 |
| original_20261201 | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| continuation_20261202 | 0 | 0 | 0 | — / — | — | 0 | — | — |
| m1024-A | 22 | 712 | 20 | 0.000262068 / 3.50504 | 4.32124 | 3 | 0.00255539 | 0.0048862 |
| m1024-B | 22 | 735 | 25 | 0.000263358 / 2.6852 | 2.60506 | 9 | 0.00251135 | 0.00479477 |
| m2048-A | 22 | 667 | 33 | 0.000259936 / 3.90872 | 3.92033 | 0 | 0.00104624 | 0.00277042 |
| m2048-B | 22 | 690 | 26 | 0.000261669 / 4.09866 | 4.00491 | 2 | 0.00103854 | 0.00280327 |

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
