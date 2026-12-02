# Resumed paired1024/2048-row four-versus-two packing comparison

Original 11 plus resumed 7 complete units across two dates. Cancelled 6 checkpointed periods remain separate and unadmitted; no partial-period stitching, new-seed replication, same-day or causal hardware claim. Same immutable pilot counts, original 15 controls and exact binaries; no calibration or threshold changes.

State: **collecting**. Closed pilot: 1/1; successful held-out units:16/18; admitted periods:128/144.

A=four packing;B=two packing;C is an untimed fresh full2048-row reference. Four disjoint full output tensors allocate72GiB at both sizes.1024-prefix and2048-full views intentionally share each backend slot base; every period validates full2048-row active outputs, including the1024-row tail.

A fresh12-condition pilot freezes separate work counts per size. Each unit has two ABBA/BAAB groups, eight periods total. Rates and interactions are paired descriptive observations, not independent samples or confidence intervals. Whole variants and row count change several factors together; no isolated warp/register/occupancy/cache/DRAM cause or serving/energy claim is made.

## 1024 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5/6 | 0.9659 [0.9423, 0.9833] | 0.9659 [0.9420, 0.9831] | 0/6 |
| 64 | 6/6 | 0.9780 [0.9618, 0.9958] | 0.9778 [0.9620, 0.9957] | 0/6 |
| 1152 | 5/6 | 0.9711 [0.9559, 0.9879] | 0.9710 [0.9557, 0.9878] | 0/6 |

## 2048 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5/6 | 0.9677 [0.9600, 0.9750] | 0.9678 [0.9600, 0.9751] | 0/6 |
| 64 | 6/6 | 0.9599 [0.9525, 0.9684] | 0.9599 [0.9524, 0.9684] | 0/6 |
| 1152 | 5/6 | 0.9607 [0.9549, 0.9659] | 0.9608 [0.9547, 0.9659] | 0/6 |

The5% preference criterion applies separately per size/pool: both clocks, all6seeds, exactness, headroom and complete telemetry. Incomplete cohorts remain pending. Interactions are (B/A1024)/(B/A2048), retained per seed/pool in interaction.csv. NVML samples are period points with raw gaps retained, not whole-session averages or energy.
