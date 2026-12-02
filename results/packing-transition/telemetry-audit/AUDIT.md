# Period NVML observation-quality audit

State: **collecting**; 6/18 timing units, 48/144 periods, 1535 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 48 | 1535 | 48 | 0.00026237 / 3.36801 | 3.45213 | 3 | 0.00235254 | 0.00459866 |
| A | 24 | 747 | 22 | 0.00026233 / 2.66398 | 2.47013 | 2 | 0.00241329 | 0.00468102 |
| B | 24 | 788 | 26 | 0.000262392 / 3.36801 | 3.45213 | 1 | 0.00229439 | 0.00451983 |
| m768-A | 12 | 383 | 11 | 0.000263359 / 2.66398 | 2.47013 | 2 | 0.00367581 | 0.00647214 |
| m768-B | 12 | 409 | 16 | 0.000262489 / 3.36801 | 3.45213 | 1 | 0.00348188 | 0.00612073 |
| m2048-A | 12 | 364 | 11 | 0.000261676 / 2.54388 | 2.39147 | 0 | 0.00108039 | 0.00279005 |
| m2048-B | 12 | 379 | 10 | 0.000262329 / 2.52861 | 2.06389 | 0 | 0.00103139 | 0.00281714 |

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
