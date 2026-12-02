# Period NVML observation-quality audit

State: **collecting**; 10/18 timing units, 80/144 periods, 2537 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 80 | 2537 | 95 | 0.000262743 / 4.01424 | 4.74807 | 6 | 0.00237715 | 0.00462299 |
| A | 40 | 1236 | 49 | 0.00026274 / 4.01424 | 4.74807 | 4 | 0.00243941 | 0.00470106 |
| B | 40 | 1301 | 46 | 0.000262764 / 3.36801 | 3.45213 | 2 | 0.00231771 | 0.00454847 |
| m768-A | 20 | 631 | 21 | 0.000263891 / 2.66398 | 3.3179 | 3 | 0.00373664 | 0.006519 |
| m768-B | 20 | 674 | 26 | 0.000262914 / 3.36801 | 3.45213 | 2 | 0.00351879 | 0.00619322 |
| m2048-A | 20 | 605 | 28 | 0.00026184 / 4.01424 | 4.74807 | 1 | 0.00108815 | 0.00280739 |
| m2048-B | 20 | 627 | 20 | 0.000262514 / 2.5412 | 2.45751 | 0 | 0.0010452 | 0.00280591 |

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
