# Period NVML observation-quality audit

State: **collecting**; 14/18 timing units, 112/144 periods, 3438 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 112 | 3438 | 124 | 0.000261823 / 4.40311 | 5.96554 | 12 | 0.00303977 | 0.00558067 |
| A | 56 | 1704 | 63 | 0.000262026 / 4.40311 | 5.96554 | 8 | 0.00307249 | 0.00560137 |
| B | 56 | 1734 | 61 | 0.000261607 / 2.72701 | 4.10142 | 4 | 0.00300735 | 0.00556014 |
| m512-A | 28 | 874 | 28 | 0.000262268 / 4.40311 | 4.47205 | 3 | 0.00500734 | 0.00829581 |
| m512-B | 28 | 882 | 30 | 0.000262496 / 2.60366 | 2.61578 | 3 | 0.00487223 | 0.00804379 |
| m2048-A | 28 | 830 | 35 | 0.000261718 / 4.24094 | 5.96554 | 5 | 0.00105967 | 0.00279835 |
| m2048-B | 28 | 852 | 31 | 0.000260481 / 2.72701 | 4.10142 | 1 | 0.00106069 | 0.00296758 |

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
