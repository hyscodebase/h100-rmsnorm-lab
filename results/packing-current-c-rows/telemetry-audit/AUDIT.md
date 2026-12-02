# Period NVML observation-quality audit

State: **collecting**; 5/18 timing units, 40/144 periods, 1237 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 40 | 1237 | 41 | 0.000262818 / 4.40311 | 4.47205 | 3 | 0.00294385 | 0.00548408 |
| A | 20 | 615 | 19 | 0.000264776 / 4.40311 | 4.47205 | 2 | 0.0029858 | 0.00545402 |
| B | 20 | 622 | 22 | 0.000260456 / 2.72701 | 4.10142 | 1 | 0.00290218 | 0.00551394 |
| m512-A | 10 | 317 | 12 | 0.000265803 / 4.40311 | 4.47205 | 1 | 0.00481414 | 0.00802412 |
| m512-B | 10 | 316 | 12 | 0.000261851 / 2.51499 | 2.49108 | 1 | 0.00466965 | 0.00763393 |
| m2048-A | 10 | 298 | 7 | 0.000263804 / 2.59804 | 3.30078 | 1 | 0.00106718 | 0.00275701 |
| m2048-B | 10 | 306 | 10 | 0.000258823 / 2.72701 | 4.10142 | 0 | 0.0010566 | 0.00330027 |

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
