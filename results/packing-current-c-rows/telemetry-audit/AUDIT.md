# Period NVML observation-quality audit

State: **collecting**; 15/18 timing units, 120/144 periods, 3670 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 120 | 3670 | 134 | 0.000261471 / 4.40311 | 5.96554 | 12 | 0.00304898 | 0.0055935 |
| A | 60 | 1820 | 70 | 0.000261798 / 4.40311 | 5.96554 | 8 | 0.00307732 | 0.00561314 |
| B | 60 | 1850 | 64 | 0.000261273 / 2.72701 | 4.10142 | 4 | 0.00302088 | 0.00557403 |
| m512-A | 30 | 932 | 32 | 0.000261935 / 4.40311 | 4.47205 | 3 | 0.00502283 | 0.00833098 |
| m512-B | 30 | 940 | 32 | 0.000261874 / 2.65027 | 2.61578 | 3 | 0.00490247 | 0.00808751 |
| m2048-A | 30 | 888 | 38 | 0.000261718 / 4.24094 | 5.96554 | 5 | 0.00105922 | 0.00279391 |
| m2048-B | 30 | 910 | 32 | 0.000260367 / 2.72701 | 4.10142 | 1 | 0.00106263 | 0.00295816 |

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
