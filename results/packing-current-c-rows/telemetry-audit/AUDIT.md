# Period NVML observation-quality audit

State: **collecting**; 1/18 timing units, 8/144 periods, 232 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 8 | 232 | 11 | 0.000268627 / 4.40311 | 4.13929 | 0 | 0.00305416 | 0.00543622 |
| A | 4 | 116 | 4 | 0.000268281 / 4.40311 | 4.13929 | 0 | 0.00314076 | 0.00565357 |
| B | 4 | 116 | 7 | 0.000268763 / 2.58179 | 4.10142 | 0 | 0.0029675 | 0.00521868 |
| m512-A | 2 | 58 | 2 | 0.0002778 / 4.40311 | 4.13929 | 0 | 0.00526282 | 0.00876769 |
| m512-B | 2 | 58 | 3 | 0.000286253 / 2.36566 | 1.36598 | 0 | 0.00491511 | 0.00789358 |
| m2048-A | 2 | 58 | 2 | 0.00026314 / 2.53341 | 3.30078 | 0 | 0.00103862 | 0.00256869 |
| m2048-B | 2 | 58 | 4 | 0.000264037 / 2.58179 | 4.10142 | 0 | 0.00103705 | 0.00256733 |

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
