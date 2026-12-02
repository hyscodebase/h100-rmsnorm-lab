# Period NVML observation-quality audit

State: **collecting**; 5/18 timing units, 40/144 periods, 1300 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 40 | 1300 | 40 | 0.000261679 / 2.66398 | 3.45213 | 2 | 0.0023202 | 0.00455179 |
| A | 20 | 633 | 18 | 0.000261964 / 2.66398 | 2.47013 | 1 | 0.00238266 | 0.00464481 |
| B | 20 | 667 | 22 | 0.000261078 / 2.60058 | 3.45213 | 1 | 0.00226046 | 0.00446282 |
| m768-A | 10 | 327 | 10 | 0.000263319 / 2.66398 | 2.47013 | 1 | 0.00360085 | 0.00637879 |
| m768-B | 10 | 349 | 13 | 0.000261309 / 2.60058 | 3.45213 | 1 | 0.00340855 | 0.00602372 |
| m2048-A | 10 | 306 | 8 | 0.000261026 / 2.54388 | 1.99658 | 0 | 0.00107555 | 0.00278427 |
| m2048-B | 10 | 318 | 9 | 0.000261048 / 2.52861 | 2.06389 | 0 | 0.00101999 | 0.00277631 |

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
