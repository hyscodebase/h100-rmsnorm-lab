# Period NVML observation-quality audit

State: **collecting**; 10/18 timing units, 80/144 periods, 2433 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 80 | 2433 | 84 | 0.000262269 / 4.40311 | 5.96554 | 8 | 0.00305495 | 0.00561582 |
| A | 40 | 1204 | 41 | 0.000262851 / 4.40311 | 5.96554 | 6 | 0.00308882 | 0.00560518 |
| B | 40 | 1229 | 43 | 0.000261579 / 2.72701 | 4.10142 | 2 | 0.00302145 | 0.00562635 |
| m512-A | 20 | 615 | 19 | 0.000262963 / 4.40311 | 4.47205 | 3 | 0.00504688 | 0.00832427 |
| m512-B | 20 | 624 | 22 | 0.000262304 / 2.55857 | 2.61578 | 2 | 0.00490627 | 0.00809163 |
| m2048-A | 20 | 589 | 22 | 0.000262791 / 4.24094 | 5.96554 | 3 | 0.00107067 | 0.00280267 |
| m2048-B | 20 | 605 | 21 | 0.000260808 / 2.72701 | 4.10142 | 0 | 0.00106539 | 0.00306788 |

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
