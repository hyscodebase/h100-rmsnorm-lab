# Period NVML observation-quality audit

State: **collecting**; 15/18 timing units, 120/144 periods, 3837 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 120 | 3837 | 143 | 0.000262309 / 4.01424 | 4.74807 | 10 | 0.00235421 | 0.00458981 |
| A | 60 | 1872 | 76 | 0.000262167 / 4.01424 | 4.74807 | 6 | 0.00241041 | 0.00467426 |
| B | 60 | 1965 | 67 | 0.0002625 / 4.00458 | 3.98098 | 4 | 0.00230045 | 0.00450902 |
| m768-A | 30 | 963 | 34 | 0.000262736 / 2.66398 | 3.3179 | 3 | 0.0036774 | 0.0064444 |
| m768-B | 30 | 1022 | 36 | 0.000261917 / 3.36801 | 3.98098 | 3 | 0.00347719 | 0.0061362 |
| m2048-A | 30 | 909 | 42 | 0.000261673 / 4.01424 | 4.74807 | 3 | 0.00107684 | 0.00281111 |
| m2048-B | 30 | 943 | 31 | 0.000263469 / 4.00458 | 3.14996 | 1 | 0.00104424 | 0.00277196 |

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
