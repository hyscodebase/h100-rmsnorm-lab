# Paired512/2048-row qualified-C-versus-four comparison

State: **collecting**. Closed pilot: 1/1; successful held-out units:13/18; admitted periods:104/144.

A=qualified current C;B=original four-physical implementation. The same C operator is the untimed fresh full2048-row reference. Four disjoint full output tensors allocate72GiB at both sizes.512-prefix and2048-full views intentionally share each backend slot base; every period validates full2048-row active outputs, including the512-row tail.

A fresh12-condition pilot freezes separate work counts per size. Each unit has two ABBA/BAAB groups, eight periods total. Rates and interactions are paired descriptive observations, not independent samples or confidence intervals. Whole variants and row count change several factors together; no isolated warp/register/occupancy/cache/DRAM cause or serving/energy claim is made.

## 512 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4/6 | 0.9888 [0.9796, 1.0000] | 0.9889 [0.9794, 0.9995] | 0/6 |
| 64 | 4/6 | 0.9861 [0.9759, 0.9941] | 0.9860 [0.9759, 0.9941] | 0/6 |
| 1152 | 5/6 | 0.9853 [0.9528, 1.0219] | 0.9850 [0.9525, 1.0219] | 0/6 |

## 2048 rows

| Pool | Paired seeds n/6 | Wall B/A median [min, max] | CUDA-event B/A median [min, max] | Complete telemetry n/6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4/6 | 0.9993 [0.9918, 1.0082] | 0.9993 [0.9918, 1.0082] | 0/6 |
| 64 | 4/6 | 0.9901 [0.9891, 0.9934] | 0.9900 [0.9891, 0.9934] | 0/6 |
| 1152 | 5/6 | 0.9893 [0.9835, 0.9951] | 0.9893 [0.9834, 0.9952] | 0/6 |

The5% preference criterion applies separately per size/pool: both clocks, all6seeds, exactness, headroom and complete telemetry. Incomplete cohorts remain pending. Interactions are (B/A512)/(B/A2048), retained per seed/pool in interaction.csv. NVML samples are period points with raw gaps retained, not whole-session averages or energy.
