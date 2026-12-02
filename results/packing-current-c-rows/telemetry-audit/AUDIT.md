# Period NVML observation-quality audit

State: **collecting**; 13/18 timing units, 104/144 periods, 3186 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 104 | 3186 | 116 | 0.00026149 / 4.40311 | 5.96554 | 10 | 0.00304005 | 0.00558555 |
| A | 52 | 1578 | 57 | 0.00026188 / 4.40311 | 5.96554 | 7 | 0.00307577 | 0.0056069 |
| B | 52 | 1608 | 59 | 0.000261113 / 2.72701 | 4.10142 | 3 | 0.00300466 | 0.00556439 |
| m512-A | 26 | 809 | 26 | 0.000262414 / 4.40311 | 4.47205 | 3 | 0.00501603 | 0.008302 |
| m512-B | 26 | 817 | 28 | 0.000262391 / 2.60366 | 2.61578 | 3 | 0.00487345 | 0.00804714 |
| m2048-A | 26 | 769 | 31 | 0.000261244 / 4.24094 | 5.96554 | 4 | 0.00106036 | 0.00280739 |
| m2048-B | 26 | 791 | 31 | 0.000259485 / 2.72701 | 4.10142 | 0 | 0.00105624 | 0.00297585 |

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
