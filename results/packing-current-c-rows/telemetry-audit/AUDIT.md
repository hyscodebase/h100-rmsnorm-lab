# Period NVML observation-quality audit

State: **collecting**; 12/18 timing units, 96/144 periods, 2934 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 96 | 2934 | 107 | 0.000261481 / 4.40311 | 5.96554 | 10 | 0.00304139 | 0.00559501 |
| A | 48 | 1452 | 53 | 0.000262026 / 4.40311 | 5.96554 | 7 | 0.00307538 | 0.00560642 |
| B | 48 | 1482 | 54 | 0.00026092 / 2.72701 | 4.10142 | 3 | 0.00300776 | 0.00558373 |
| m512-A | 24 | 743 | 24 | 0.000262391 / 4.40311 | 4.47205 | 3 | 0.00502544 | 0.00830736 |
| m512-B | 24 | 753 | 26 | 0.00026195 / 2.60366 | 2.61578 | 3 | 0.00488156 | 0.00806571 |
| m2048-A | 24 | 709 | 29 | 0.000261712 / 4.24094 | 5.96554 | 4 | 0.00105873 | 0.00281325 |
| m2048-B | 24 | 729 | 28 | 0.000259538 / 2.72701 | 4.10142 | 0 | 0.00105639 | 0.002999 |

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
