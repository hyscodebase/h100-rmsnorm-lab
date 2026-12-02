# Period NVML observation-quality audit

State: **collecting**; 9/18 timing units, 72/144 periods, 2202 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 72 | 2202 | 78 | 0.000262853 / 4.40311 | 5.96554 | 7 | 0.00303195 | 0.00557952 |
| A | 36 | 1089 | 37 | 0.000263307 / 4.40311 | 5.96554 | 5 | 0.00307265 | 0.0055622 |
| B | 36 | 1113 | 41 | 0.000262343 / 2.72701 | 4.10142 | 2 | 0.0029917 | 0.00559666 |
| m512-A | 18 | 559 | 18 | 0.00026319 / 4.40311 | 4.47205 | 2 | 0.00500173 | 0.00826135 |
| m512-B | 18 | 566 | 21 | 0.000262484 / 2.55857 | 2.61578 | 2 | 0.00484456 | 0.00800063 |
| m2048-A | 18 | 530 | 19 | 0.00026337 / 4.24094 | 5.96554 | 3 | 0.0010709 | 0.00276135 |
| m2048-B | 18 | 547 | 20 | 0.000261605 / 2.72701 | 4.10142 | 0 | 0.00105968 | 0.00308998 |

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
