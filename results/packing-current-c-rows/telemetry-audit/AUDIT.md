# Period NVML observation-quality audit

State: **collecting**; 2/18 timing units, 16/144 periods, 485 recorded samples. Partial data remains partial. Frozen eligibility is unchanged.

| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 16 | 485 | 18 | 0.000264233 / 4.40311 | 4.13929 | 0 | 0.00291638 | 0.00524568 |
| A | 8 | 241 | 8 | 0.000266303 / 4.40311 | 4.13929 | 0 | 0.00296094 | 0.00538827 |
| B | 8 | 244 | 10 | 0.000258752 / 2.58179 | 4.10142 | 0 | 0.00287198 | 0.00510364 |
| m512-A | 4 | 123 | 6 | 0.000277582 / 4.40311 | 4.13929 | 0 | 0.00480273 | 0.00800289 |
| m512-B | 4 | 124 | 5 | 0.000260017 / 2.36688 | 1.36709 | 0 | 0.00463033 | 0.00745509 |
| m2048-A | 4 | 118 | 2 | 0.000262961 / 2.53341 | 3.30078 | 0 | 0.00106618 | 0.00269846 |
| m2048-B | 4 | 120 | 5 | 0.000258551 / 2.58179 | 4.10142 | 0 | 0.00106694 | 0.00268974 |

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
