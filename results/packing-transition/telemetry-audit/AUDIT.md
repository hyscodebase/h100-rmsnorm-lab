# Period NVML observation-quality audit

State: **collecting**; 13/18 timing units, 104/144 periods, 3333 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 104 | 3333 | 127 | 0.000262792 / 4.01424 | 4.74807 | 9 | 0.0023506 | 0.00459043 |
| A | 52 | 1625 | 66 | 0.000262736 / 4.01424 | 4.74807 | 6 | 0.00240093 | 0.00466163 |
| B | 52 | 1708 | 61 | 0.000262822 / 4.00458 | 3.98098 | 3 | 0.0023025 | 0.00452238 |
| m768-A | 26 | 836 | 30 | 0.00026377 / 2.66398 | 3.3179 | 3 | 0.00365626 | 0.00640519 |
| m768-B | 26 | 889 | 35 | 0.000262708 / 3.36801 | 3.98098 | 3 | 0.00347476 | 0.00613663 |
| m2048-A | 26 | 789 | 36 | 0.000261757 / 4.01424 | 4.74807 | 3 | 0.00107959 | 0.0028264 |
| m2048-B | 26 | 819 | 26 | 0.00026317 / 4.00458 | 3.14996 | 0 | 0.00104902 | 0.00279626 |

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
