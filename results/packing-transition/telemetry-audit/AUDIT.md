# Period NVML observation-quality audit

State: **complete**; 18/18 timing units, 144/144 periods, 4603 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 144 | 4603 | 174 | 0.0002626 / 4.01424 | 4.74807 | 12 | 0.00234201 | 0.00457968 |
| A | 72 | 2244 | 91 | 0.000262341 / 4.01424 | 4.74807 | 7 | 0.0024019 | 0.00466383 |
| B | 72 | 2359 | 83 | 0.000262833 / 4.00458 | 3.98098 | 5 | 0.00228477 | 0.00449926 |
| m768-A | 36 | 1153 | 45 | 0.000263417 / 2.66398 | 3.43083 | 4 | 0.0036619 | 0.0064263 |
| m768-B | 36 | 1226 | 45 | 0.000262494 / 3.36801 | 3.98098 | 3 | 0.00345108 | 0.0061013 |
| m2048-A | 36 | 1091 | 46 | 0.000261594 / 4.01424 | 4.74807 | 3 | 0.00107786 | 0.00281178 |
| m2048-B | 36 | 1133 | 38 | 0.000263469 / 4.00458 | 3.31125 | 2 | 0.00104231 | 0.00279261 |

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
