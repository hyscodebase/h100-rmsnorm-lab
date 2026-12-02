# Period NVML observation-quality audit

State: **collecting**; 14/18 timing units, 112/144 periods, 3602 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 112 | 3602 | 134 | 0.000262724 / 4.01424 | 4.74807 | 9 | 0.00234297 | 0.00457638 |
| A | 56 | 1757 | 70 | 0.000262527 / 4.01424 | 4.74807 | 6 | 0.00240046 | 0.0046618 |
| B | 56 | 1845 | 64 | 0.00026295 / 4.00458 | 3.98098 | 3 | 0.00228801 | 0.00449473 |
| m768-A | 28 | 906 | 32 | 0.000263338 / 2.66398 | 3.3179 | 3 | 0.00365403 | 0.00640867 |
| m768-B | 28 | 962 | 35 | 0.000262426 / 3.36801 | 3.98098 | 3 | 0.00344662 | 0.00609478 |
| m2048-A | 28 | 851 | 38 | 0.00026184 / 4.01424 | 4.74807 | 3 | 0.00107544 | 0.00281535 |
| m2048-B | 28 | 883 | 29 | 0.000263758 / 4.00458 | 3.14996 | 0 | 0.0010445 | 0.00277743 |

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
