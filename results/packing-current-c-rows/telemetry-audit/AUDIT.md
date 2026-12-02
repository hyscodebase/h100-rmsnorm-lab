# Period NVML observation-quality audit

State: **complete**; 18/18 timing units, 144/144 periods, 4398 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 144 | 4398 | 168 | 0.000261471 / 4.40311 | 5.96554 | 15 | 0.00304756 | 0.00559034 |
| A | 72 | 2180 | 87 | 0.000261798 / 4.40311 | 5.96554 | 9 | 0.003074 | 0.00559461 |
| B | 72 | 2218 | 81 | 0.000261245 / 3.02579 | 4.13431 | 6 | 0.00302136 | 0.00558612 |
| m512-A | 36 | 1116 | 41 | 0.0002621 / 4.40311 | 4.47205 | 3 | 0.00502391 | 0.00831862 |
| m512-B | 36 | 1128 | 38 | 0.000262313 / 3.02579 | 4.13431 | 3 | 0.00491385 | 0.00811275 |
| m2048-A | 36 | 1064 | 46 | 0.000261226 / 4.24094 | 5.96554 | 6 | 0.00105453 | 0.00277341 |
| m2048-B | 36 | 1090 | 43 | 0.000259994 / 2.78658 | 4.10142 | 3 | 0.00105327 | 0.00295856 |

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
