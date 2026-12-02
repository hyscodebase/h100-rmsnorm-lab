# Ready thread versus independent-process scalar sampling

State: **complete**. Closed pilot:1/1; held-out units:18/18; admitted periods:72/72.

A=same-process initialized thread; B=independent initialized process. Both GPU arms execute the identical original four-packing kernel, reset, full2048-row inputs/outputs and72GiB allocation. Current C is only an untimed exactness reference. READY precedes every measured GPU interval and source/native lifecycle qualification is separate from later coverage outcomes.

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6/6 | 0.9949 [0.9940, 1.0081] | 0.9949 [0.9940, 1.0081] | 0/6 |
| 64 | 6/6 | 1.0005 [1.0004, 1.0006] | 1.0005 [1.0003, 1.0006] | 0/6 |
| 1152 | 6/6 | 1.0002 [1.0001, 1.0014] | 1.0002 [1.0001, 1.0014] | 0/6 |

The global chosen operational criterion requires all36 process periods to satisfy the original start/status/1.5s-gap component, explicit orderly lifecycle and the separately added no-query-end-overrun guard. All18 paired B/A wall and event throughput ratios must also be >=.99 with exactness/headroom. A method comparison changes IPC, interpreter placement and scheduling jointly; it does not isolate GIL/NVML/driver causes.

Every retained frame is reclassified from transported raw bytes. Missing fields, errors, out-of-window points, query-end overruns and failures remain visible. Point observations are not time-weighted usage or energy. Parent replay CPU excludes the separate reader process; reader-loop/whole-process counters have separate scopes. No total CPU savings, independent-sample CI or serving/default-engine claim.

Global process-method eligibility: False. All registered units are collected; an unmet operational criterion is a completed negative result.
