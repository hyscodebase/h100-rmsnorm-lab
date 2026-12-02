# Period NVML observation-quality audit

State: **collecting**; 16/18 timing units, 128/144 periods, 3920 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 128 | 3920 | 144 | 0.000261416 / 4.40311 | 5.96554 | 13 | 0.00304209 | 0.00558722 |
| A | 64 | 1942 | 74 | 0.000261798 / 4.40311 | 5.96554 | 9 | 0.00306993 | 0.00559652 |
| B | 64 | 1978 | 70 | 0.000261014 / 2.72701 | 4.13431 | 4 | 0.0030145 | 0.005578 |
| m512-A | 32 | 996 | 35 | 0.000262239 / 4.40311 | 4.47205 | 3 | 0.00500701 | 0.0082991 |
| m512-B | 32 | 1006 | 36 | 0.000261849 / 2.65027 | 4.13431 | 3 | 0.00489168 | 0.00807387 |
| m2048-A | 32 | 946 | 39 | 0.000261186 / 4.24094 | 5.96554 | 6 | 0.00105863 | 0.00279039 |
| m2048-B | 32 | 972 | 34 | 0.000260203 / 2.72701 | 4.10142 | 1 | 0.00105835 | 0.00297715 |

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
