# Paired512/2048-row four-versus-two packing comparison

State: **collecting**. Closed pilot: 1/1; successful held-out units:9/18; admitted periods:72/144.

A=four packing;B=two packing;C is an untimed fresh full2048-row reference. Four disjoint full output tensors allocate72GiB at both sizes.512-prefix and2048-full views intentionally share each backend slot base; every period validates full2048-row active outputs, including the512-row tail.

A fresh12-condition pilot freezes separate work counts per size. Each unit has two ABBA/BAAB groups, eight periods total. Rates and interactions are paired descriptive observations, not independent samples or confidence intervals. Whole variants and row count change several factors together; no isolated warp/register/occupancy/cache/DRAM cause or serving/energy claim is made.

## 512 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3/6 | 0.8696 [0.8687, 0.8784] | 0.8690 [0.8675, 0.8773] | 0/6 |
| 64 | 3/6 | 0.8836 [0.8701, 0.9149] | 0.8830 [0.8694, 0.9141] | 0/6 |
| 1152 | 3/6 | 0.8919 [0.8764, 0.9300] | 0.8915 [0.8757, 0.9294] | 0/6 |

## 2048 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3/6 | 0.9662 [0.9615, 0.9693] | 0.9662 [0.9615, 0.9693] | 0/6 |
| 64 | 3/6 | 0.9589 [0.9533, 0.9594] | 0.9588 [0.9532, 0.9595] | 0/6 |
| 1152 | 3/6 | 0.9593 [0.9549, 0.9608] | 0.9593 [0.9548, 0.9607] | 0/6 |

The5% preference criterion applies separately per size/pool: both clocks, all6seeds, exactness, headroom and complete telemetry. Incomplete cohorts remain pending. Interactions are (B/A512)/(B/A2048), retained per seed/pool in interaction.csv. NVML samples are period points with raw gaps retained, not whole-session averages or energy.
