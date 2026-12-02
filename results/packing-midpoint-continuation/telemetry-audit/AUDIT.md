# Period NVML observation-quality audit

State: **collecting**; 14/18 timing units, 112/144 periods, 3604 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 112 | 3604 | 135 | 0.000261565 / 4.09866 | 4.32124 | 19 | 0.00178856 | 0.00380431 |
| A | 56 | 1775 | 72 | 0.000260921 / 3.90872 | 4.32124 | 5 | 0.00180369 | 0.00382851 |
| B | 56 | 1829 | 63 | 0.000262007 / 4.09866 | 4.00491 | 14 | 0.00177392 | 0.00378089 |
| original_20261201 | 88 | 2804 | 104 | 0.000262025 / 4.09866 | 4.32124 | 14 | 0.00180999 | 0.00384421 |
| continuation_20261202 | 24 | 800 | 31 | 0.00025985 / 3.59268 | 3.66866 | 5 | 0.00171346 | 0.00366453 |
| m1024-A | 28 | 922 | 27 | 0.000262105 / 3.50504 | 4.32124 | 5 | 0.00251423 | 0.00483382 |
| m1024-B | 28 | 950 | 32 | 0.000262611 / 3.59268 | 2.61653 | 10 | 0.0024667 | 0.00471961 |
| m2048-A | 28 | 853 | 45 | 0.000259758 / 3.90872 | 3.92033 | 0 | 0.00103705 | 0.00274383 |
| m2048-B | 28 | 879 | 31 | 0.000261366 / 4.09866 | 4.00491 | 4 | 0.00103406 | 0.00277838 |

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
