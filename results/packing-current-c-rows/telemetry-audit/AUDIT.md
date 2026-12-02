# Period NVML observation-quality audit

State: **collecting**; 17/18 timing units, 136/144 periods, 4148 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 136 | 4148 | 157 | 0.000261537 / 4.40311 | 5.96554 | 14 | 0.00305053 | 0.00559567 |
| A | 68 | 2056 | 80 | 0.000261837 / 4.40311 | 5.96554 | 9 | 0.0030779 | 0.00560312 |
| B | 68 | 2092 | 77 | 0.000261307 / 2.72701 | 4.13431 | 5 | 0.0030234 | 0.0055883 |
| m512-A | 34 | 1052 | 39 | 0.000262423 / 4.40311 | 4.47205 | 3 | 0.0050295 | 0.0083263 |
| m512-B | 34 | 1064 | 37 | 0.000262051 / 2.65027 | 4.13431 | 3 | 0.00491765 | 0.00811342 |
| m2048-A | 34 | 1004 | 41 | 0.000260992 / 4.24094 | 5.96554 | 6 | 0.00105878 | 0.00278574 |
| m2048-B | 34 | 1028 | 40 | 0.00026031 / 2.72701 | 4.10142 | 2 | 0.00105499 | 0.00296432 |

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
