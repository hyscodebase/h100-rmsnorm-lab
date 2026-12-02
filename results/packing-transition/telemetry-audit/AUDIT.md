# Period NVML observation-quality audit

State: **collecting**; 11/18 timing units, 88/144 periods, 2803 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 88 | 2803 | 105 | 0.000262615 / 4.01424 | 4.74807 | 7 | 0.00236051 | 0.00460269 |
| A | 44 | 1366 | 54 | 0.000262593 / 4.01424 | 4.74807 | 5 | 0.00241655 | 0.00467491 |
| B | 44 | 1437 | 51 | 0.000262706 / 4.00458 | 3.98098 | 2 | 0.00230702 | 0.00453374 |
| m768-A | 22 | 699 | 25 | 0.000263427 / 2.66398 | 3.3179 | 3 | 0.00369259 | 0.00644657 |
| m768-B | 22 | 746 | 30 | 0.000262539 / 3.36801 | 3.98098 | 2 | 0.00349621 | 0.00616657 |
| m2048-A | 22 | 667 | 29 | 0.000261864 / 4.01424 | 4.74807 | 2 | 0.0010836 | 0.00282425 |
| m2048-B | 22 | 691 | 21 | 0.000263025 / 4.00458 | 3.14996 | 0 | 0.0010426 | 0.00279761 |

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
