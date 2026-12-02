# Period NVML observation-quality audit

State: **collecting**; 6/18 timing units, 48/144 periods, 1468 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 48 | 1468 | 51 | 0.000262056 / 4.40311 | 4.47205 | 3 | 0.00298214 | 0.00552706 |
| A | 24 | 729 | 23 | 0.00026392 / 4.40311 | 4.47205 | 2 | 0.00302994 | 0.00550883 |
| B | 24 | 739 | 28 | 0.000260052 / 2.72701 | 4.10142 | 1 | 0.00293471 | 0.00554514 |
| m512-A | 12 | 373 | 14 | 0.000265573 / 4.40311 | 4.47205 | 1 | 0.0049228 | 0.00816054 |
| m512-B | 12 | 374 | 16 | 0.00026153 / 2.55857 | 2.61578 | 1 | 0.00474588 | 0.00775281 |
| m2048-A | 12 | 356 | 9 | 0.000262879 / 2.59804 | 3.30078 | 1 | 0.0010677 | 0.00275992 |
| m2048-B | 12 | 365 | 12 | 0.000258908 / 2.72701 | 4.10142 | 0 | 0.00106148 | 0.00326182 |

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
