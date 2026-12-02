# Period NVML observation-quality audit

State: **collecting**; 1/18 timing units, 8/144 periods, 236 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 8 | 236 | 7 | 0.000263475 / 2.66398 | 2.47013 | 0 | 0.00258165 | 0.00497154 |
| A | 4 | 115 | 4 | 0.000263545 / 2.66398 | 2.47013 | 0 | 0.00263486 | 0.00505036 |
| B | 4 | 121 | 3 | 0.000262854 / 2.41635 | 1.41652 | 0 | 0.0025304 | 0.00489562 |
| m768-A | 2 | 57 | 2 | 0.000263294 / 2.66398 | 2.47013 | 0 | 0.00419783 | 0.0073004 |
| m768-B | 2 | 60 | 2 | 0.000260898 / 2.41635 | 1.41652 | 0 | 0.00397571 | 0.00693889 |
| m2048-A | 2 | 58 | 2 | 0.000284259 / 2.1412 | 1.14138 | 0 | 0.00111365 | 0.00286045 |
| m2048-B | 2 | 61 | 1 | 0.000272915 / 1.58844 | 0.59426 | 0 | 0.00111836 | 0.00289938 |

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
