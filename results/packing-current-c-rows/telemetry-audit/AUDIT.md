# Period NVML observation-quality audit

State: **collecting**; 7/18 timing units, 56/144 periods, 1720 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 56 | 1720 | 60 | 0.000261624 / 4.40311 | 5.96554 | 5 | 0.00298963 | 0.00553083 |
| A | 28 | 852 | 26 | 0.000263049 / 4.40311 | 5.96554 | 3 | 0.00304518 | 0.00552928 |
| B | 28 | 868 | 34 | 0.000260392 / 2.72701 | 4.10142 | 2 | 0.00293471 | 0.00553236 |
| m512-A | 14 | 436 | 14 | 0.000263821 / 4.40311 | 4.47205 | 2 | 0.00495026 | 0.00819919 |
| m512-B | 14 | 441 | 18 | 0.00026138 / 2.55857 | 2.61578 | 2 | 0.00473992 | 0.00779954 |
| m2048-A | 14 | 416 | 12 | 0.000262763 / 4.24094 | 5.96554 | 1 | 0.00106545 | 0.00275474 |
| m2048-B | 14 | 427 | 16 | 0.00025919 / 2.72701 | 4.10142 | 0 | 0.0010516 | 0.00316734 |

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
