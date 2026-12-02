# Matched full versus explicitly memory-omitting process queries

State: **collecting**. Closed pilot:1/1; held-out units:12/18; admitted periods:48/72.

A=initialized independent process with full scalar queries; B=initialized independent process omitting only live memory-information queries. Both GPU arms execute the identical original four-packing/reset, full2048-row exactness checks and72GiB allocation. READY/profile identity precedes measured GPU work. Native lifecycle qualification is separate from loaded coverage.

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4/6 | 0.9942 [0.9940, 1.0004] | 0.9942 [0.9938, 1.0004] | 0/6 |
| 64 | 4/6 | 1.0006 [1.0004, 1.0007] | 1.0006 [1.0003, 1.0007] | 0/6 |
| 1152 | 4/6 | 1.0002 [0.9980, 1.0003] | 1.0002 [0.9980, 1.0003] | 0/6 |

The table retains the earlier full-field telemetry criterion; B cannot satisfy it because used/total/free memory are explicitly null. Separate A/B common-field period counts are in primary.csv. The narrower chosen criterion requires all36 B periods to pass actual utilization/power/temperature fields/API statuses, original1.5s start/edge gaps, orderly lifecycle and no missing/backwards/query-end-overrun guard; all18 paired wall/event ratios must be>=.99 with exactness/headroom.

A full-profile memory-only error can leave common fields valid while full-field coverage fails; all statuses and errors remain. No cached, zero-filled or interpolated memory is allowed. Allocation/headroom checks outside B intervals are separately scoped and do not provide B continuous memory coverage. Query-policy changes also change scheduling and driver interaction; host wrappers do not establish pure API latency or a GIL/driver cause.

Every retained frame is reclassified from authenticated raw bytes. Both parent replay CPU counters omit their separate reader processes. Reader-loop and whole-process-at-close scopes remain separate. Point resources are not time-weighted whole-session utilization or energy. No independent-sample CI or serving/default-engine claim.

Narrower common-field policy eligibility: False. This does not replace the earlier full-memory requirement; partial data remains pending.
