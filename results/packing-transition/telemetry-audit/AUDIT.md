# Period NVML observation-quality audit

State: **collecting**; 8/18 timing units, 64/144 periods, 2035 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 64 | 2035 | 71 | 0.000262392 / 4.01424 | 4.74807 | 3 | 0.00237453 | 0.00462208 |
| A | 32 | 991 | 35 | 0.00026259 / 4.01424 | 4.74807 | 2 | 0.00243281 | 0.0046952 |
| B | 32 | 1044 | 36 | 0.000262361 / 3.36801 | 3.45213 | 1 | 0.00231883 | 0.00455221 |
| m768-A | 16 | 507 | 18 | 0.000263891 / 2.66398 | 3.3179 | 2 | 0.00371668 | 0.00650657 |
| m768-B | 16 | 541 | 21 | 0.000262673 / 3.36801 | 3.45213 | 1 | 0.00352218 | 0.0061961 |
| m2048-A | 16 | 484 | 17 | 0.000261586 / 4.01424 | 4.74807 | 0 | 0.00108821 | 0.00279814 |
| m2048-B | 16 | 503 | 15 | 0.000261965 / 2.53997 | 2.21918 | 0 | 0.00104282 | 0.00280903 |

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
