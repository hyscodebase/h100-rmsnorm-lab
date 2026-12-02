# Period NVML observation-quality audit

State: **collecting**; 2/18 timing units, 16/144 periods, 502 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 16 | 502 | 17 | 0.00026167 / 2.66398 | 3.45213 | 0 | 0.00239458 | 0.00466759 |
| A | 8 | 245 | 7 | 0.000262194 / 2.66398 | 2.47013 | 0 | 0.00246279 | 0.00480245 |
| B | 8 | 257 | 10 | 0.000260895 / 2.50118 | 3.45213 | 0 | 0.00232917 | 0.00453825 |
| m768-A | 4 | 125 | 4 | 0.000262049 / 2.66398 | 2.47013 | 0 | 0.00378117 | 0.00669275 |
| m768-B | 4 | 132 | 6 | 0.000260451 / 2.50118 | 3.45213 | 0 | 0.00356959 | 0.00626616 |
| m2048-A | 4 | 120 | 3 | 0.000262262 / 2.43145 | 1.43173 | 0 | 0.0010984 | 0.00284616 |
| m2048-B | 4 | 125 | 4 | 0.000261761 / 2.15401 | 1.15421 | 0 | 0.00103731 | 0.0027387 |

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
