# Period NVML observation-quality audit

State: **collecting**; 9/18 timing units, 72/144 periods, 2302 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 72 | 2302 | 86 | 0.000262216 / 4.01424 | 4.74807 | 4 | 0.00235926 | 0.00459452 |
| A | 36 | 1121 | 46 | 0.0002623 / 4.01424 | 4.74807 | 3 | 0.00241718 | 0.00466142 |
| B | 36 | 1181 | 40 | 0.000262004 / 3.36801 | 3.45213 | 1 | 0.00230402 | 0.00453071 |
| m768-A | 18 | 575 | 19 | 0.000263359 / 2.66398 | 3.3179 | 3 | 0.00369517 | 0.00646753 |
| m768-B | 18 | 614 | 22 | 0.000262426 / 3.36801 | 3.45213 | 1 | 0.00348933 | 0.00615965 |
| m2048-A | 18 | 546 | 27 | 0.000261567 / 4.01424 | 4.74807 | 0 | 0.00107343 | 0.00276235 |
| m2048-B | 18 | 567 | 18 | 0.000261764 / 2.53997 | 2.21918 | 0 | 0.00103776 | 0.00279054 |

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
