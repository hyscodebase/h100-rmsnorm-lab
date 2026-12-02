# Period NVML observation-quality audit

State: **collecting**; 4/18 timing units, 32/144 periods, 1036 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 32 | 1036 | 32 | 0.000260975 / 2.66398 | 3.45213 | 0 | 0.00234125 | 0.00458256 |
| A | 16 | 505 | 14 | 0.000261369 / 2.66398 | 2.47013 | 0 | 0.00240268 | 0.00468566 |
| B | 16 | 531 | 18 | 0.00026045 / 2.52861 | 3.45213 | 0 | 0.00228242 | 0.00448381 |
| m768-A | 8 | 261 | 8 | 0.00026233 / 2.66398 | 2.47013 | 0 | 0.00363284 | 0.00644403 |
| m768-B | 8 | 277 | 10 | 0.000260651 / 2.52242 | 3.45213 | 0 | 0.00344695 | 0.00608365 |
| m2048-A | 8 | 244 | 6 | 0.000260559 / 2.50362 | 1.50381 | 0 | 0.00108558 | 0.00280302 |
| m2048-B | 8 | 254 | 8 | 0.000260175 / 2.52861 | 2.06389 | 0 | 0.00102946 | 0.00276247 |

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
