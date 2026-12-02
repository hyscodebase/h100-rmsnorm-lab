# Period NVML observation-quality audit

State: **collecting**; 16/18 timing units, 128/144 periods, 4104 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 128 | 4104 | 156 | 0.000262358 / 4.01424 | 4.74807 | 10 | 0.00234293 | 0.00457825 |
| A | 64 | 2002 | 85 | 0.000262094 / 4.01424 | 4.74807 | 6 | 0.00239689 | 0.00465226 |
| B | 64 | 2102 | 71 | 0.000262769 / 4.00458 | 3.98098 | 4 | 0.00229135 | 0.00450748 |
| m768-A | 32 | 1031 | 41 | 0.00026263 / 2.66398 | 3.43083 | 3 | 0.00364888 | 0.00639876 |
| m768-B | 32 | 1094 | 37 | 0.000262409 / 3.36801 | 3.98098 | 3 | 0.00346007 | 0.00612154 |
| m2048-A | 32 | 971 | 44 | 0.000261588 / 4.01424 | 4.74807 | 3 | 0.0010767 | 0.00281065 |
| m2048-B | 32 | 1008 | 34 | 0.000263472 / 4.00458 | 3.31125 | 1 | 0.00104165 | 0.00278159 |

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
