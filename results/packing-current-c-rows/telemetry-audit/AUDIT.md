# Period NVML observation-quality audit

State: **collecting**; 3/18 timing units, 24/144 periods, 737 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 24 | 737 | 25 | 0.000264268 / 4.40311 | 4.13929 | 0 | 0.00292617 | 0.00530674 |
| A | 12 | 367 | 10 | 0.000265803 / 4.40311 | 4.13929 | 0 | 0.00295885 | 0.00543147 |
| B | 12 | 370 | 15 | 0.000261296 / 2.72701 | 4.10142 | 0 | 0.00289355 | 0.00518221 |
| m512-A | 6 | 189 | 7 | 0.000267798 / 4.40311 | 4.13929 | 0 | 0.00477229 | 0.00801544 |
| m512-B | 6 | 188 | 7 | 0.000261716 / 2.51499 | 1.5498 | 0 | 0.00467243 | 0.00759344 |
| m2048-A | 6 | 178 | 3 | 0.000264632 / 2.53341 | 3.30078 | 0 | 0.00105988 | 0.00272561 |
| m2048-B | 6 | 182 | 8 | 0.000260895 / 2.72701 | 4.10142 | 0 | 0.0010496 | 0.00268279 |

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
