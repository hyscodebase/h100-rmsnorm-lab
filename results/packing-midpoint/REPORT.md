# Paired1024/2048-row four-versus-two packing comparison

State: **collecting**. Closed pilot: 1/1; successful held-out units:3/18; admitted periods:24/144.

A=four packing;B=two packing;C is an untimed fresh full2048-row reference. Four disjoint full output tensors allocate72GiB at both sizes.1024-prefix and2048-full views intentionally share each backend slot base; every period validates full2048-row active outputs, including the1024-row tail.

A fresh12-condition pilot freezes separate work counts per size. Each unit has two ABBA/BAAB groups, eight periods total. Rates and interactions are paired descriptive observations, not independent samples or confidence intervals. Whole variants and row count change several factors together; no isolated warp/register/occupancy/cache/DRAM cause or serving/energy claim is made.

## 1024 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1/6 | 0.9833 [0.9833, 0.9833] | 0.9831 [0.9831, 0.9831] | 0/6 |
| 64 | 1/6 | 0.9958 [0.9958, 0.9958] | 0.9957 [0.9957, 0.9957] | 0/6 |
| 1152 | 1/6 | 0.9875 [0.9875, 0.9875] | 0.9875 [0.9875, 0.9875] | 0/6 |

## 2048 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1/6 | 0.9677 [0.9677, 0.9677] | 0.9678 [0.9678, 0.9678] | 0/6 |
| 64 | 1/6 | 0.9608 [0.9608, 0.9608] | 0.9609 [0.9609, 0.9609] | 0/6 |
| 1152 | 1/6 | 0.9613 [0.9613, 0.9613] | 0.9614 [0.9614, 0.9614] | 0/6 |

The5% preference criterion applies separately per size/pool: both clocks, all6seeds, exactness, headroom and complete telemetry. Incomplete cohorts remain pending. Interactions are (B/A1024)/(B/A2048), retained per seed/pool in interaction.csv. NVML samples are period points with raw gaps retained, not whole-session averages or energy.
