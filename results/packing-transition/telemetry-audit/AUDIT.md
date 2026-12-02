# Period NVML observation-quality audit

State: **collecting**; 3/18 timing units, 24/144 periods, 769 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 24 | 769 | 27 | 0.000261761 / 2.66398 | 3.45213 | 0 | 0.00237602 | 0.00463297 |
| A | 12 | 376 | 11 | 0.000262066 / 2.66398 | 2.47013 | 0 | 0.0024405 | 0.00476306 |
| B | 12 | 393 | 16 | 0.000261545 / 2.52861 | 3.45213 | 0 | 0.0023142 | 0.00450824 |
| m768-A | 6 | 194 | 7 | 0.000262749 / 2.66398 | 2.47013 | 0 | 0.00370645 | 0.00658301 |
| m768-B | 6 | 204 | 9 | 0.000261532 / 2.52242 | 3.45213 | 0 | 0.0035196 | 0.00619023 |
| m2048-A | 6 | 182 | 4 | 0.00026124 / 2.50362 | 1.50381 | 0 | 0.00110385 | 0.00284147 |
| m2048-B | 6 | 189 | 7 | 0.000261569 / 2.52861 | 2.06389 | 0 | 0.00103505 | 0.00272336 |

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
