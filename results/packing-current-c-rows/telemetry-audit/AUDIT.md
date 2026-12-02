# Period NVML observation-quality audit

State: **collecting**; 4/18 timing units, 32/144 periods, 987 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 32 | 987 | 31 | 0.000263839 / 4.40311 | 4.13929 | 2 | 0.00294715 | 0.00551449 |
| A | 16 | 491 | 14 | 0.000265803 / 4.40311 | 4.13929 | 1 | 0.00297564 | 0.00545308 |
| B | 16 | 496 | 17 | 0.000260899 / 2.72701 | 4.10142 | 1 | 0.00291878 | 0.00557562 |
| m512-A | 8 | 253 | 8 | 0.000266938 / 4.40311 | 4.13929 | 1 | 0.00479764 | 0.0080298 |
| m512-B | 8 | 252 | 8 | 0.000261883 / 2.51499 | 1.5498 | 1 | 0.00470186 | 0.00767284 |
| m2048-A | 8 | 238 | 6 | 0.000265025 / 2.59804 | 3.30078 | 0 | 0.00106505 | 0.00275107 |
| m2048-B | 8 | 244 | 9 | 0.000259825 / 2.72701 | 4.10142 | 0 | 0.00105973 | 0.00338903 |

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
