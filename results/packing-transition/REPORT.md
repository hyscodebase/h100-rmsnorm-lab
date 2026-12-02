# Paired768/2048-row four-versus-two packing comparison

State: **collecting**. Closed pilot: 1/1; successful held-out units:16/18; admitted periods:128/144.

A=four packing;B=two packing;C is an untimed fresh full2048-row reference. Four disjoint full output tensors allocate72GiB at both sizes.768-prefix and2048-full views intentionally share each backend slot base; every period validates full2048-row active outputs, including the768-row tail.

A fresh12-condition pilot freezes separate work counts per size. Each unit has two ABBA/BAAB groups, eight periods total. Rates and interactions are paired descriptive observations, not independent samples or confidence intervals. Whole variants and row count change several factors together; no isolated warp/register/occupancy/cache/DRAM cause or serving/energy claim is made.

## 768 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5/6 | 0.9550 [0.9432, 0.9711] | 0.9549 [0.9430, 0.9711] | 0/6 |
| 64 | 6/6 | 0.9487 [0.9220, 0.9523] | 0.9476 [0.9216, 0.9521] | 0/6 |
| 1152 | 5/6 | 0.9453 [0.9343, 0.9718] | 0.9448 [0.9337, 0.9718] | 0/6 |

## 2048 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5/6 | 0.9677 [0.9643, 0.9746] | 0.9676 [0.9642, 0.9745] | 0/6 |
| 64 | 6/6 | 0.9600 [0.9545, 0.9682] | 0.9600 [0.9544, 0.9681] | 0/6 |
| 1152 | 5/6 | 0.9606 [0.9594, 0.9687] | 0.9605 [0.9592, 0.9687] | 0/6 |

The5% preference criterion applies separately per size/pool: both clocks, all6seeds, exactness, headroom and complete telemetry. Incomplete cohorts remain pending. Interactions are (B/A768)/(B/A2048), retained per seed/pool in interaction.csv. NVML samples are period points with raw gaps retained, not whole-session averages or energy.
