# 별도로 등록한 세 패킹 비교 자료의 병렬 정리

Descriptive juxtaposition of three separately registered matched cohorts. Different seed grids and collection episodes remain separate; no pooling, independent-sample CI, universal row threshold, isolated hardware cause or serving/default claim. The resumed1024cohort retains its11+7episode boundary and excludes its6interrupted periods. Full-memory telemetry failures still block original operational preference.

| Cohort | Rows | Pool | Matched n | Four/two wall gain median [min,max] % | Event gain median [min,max] % | Four >=5% performance component | Original operational eligibility |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| packing-row-factorial | 512 | 1 | 6 | 14.972 [12.450,15.117] | 15.069 [12.606,15.271] | True | False |
| packing-row-factorial | 512 | 64 | 6 | 13.147 [9.307,14.926] | 13.246 [9.403,15.019] | True | False |
| packing-row-factorial | 512 | 1152 | 6 | 12.103 [7.527,14.103] | 12.105 [7.597,14.199] | True | False |
| packing-row-factorial | 2048 | 1 | 6 | 3.419 [2.666,4.000] | 3.423 [2.664,4.007] | False | False |
| packing-row-factorial | 2048 | 64 | 6 | 4.261 [3.875,4.898] | 4.262 [3.866,4.911] | False | False |
| packing-row-factorial | 2048 | 1152 | 6 | 4.170 [3.861,4.728] | 4.168 [3.864,4.735] | False | False |
| packing-midpoint-continuation | 1024 | 1 | 6 | 3.668 [1.701,6.124] | 3.676 [1.715,6.157] | False | False |
| packing-midpoint-continuation | 1024 | 64 | 6 | 2.249 [0.418,3.975] | 2.266 [0.429,3.954] | False | False |
| packing-midpoint-continuation | 1024 | 1152 | 6 | 2.974 [1.229,4.617] | 2.982 [1.239,4.633] | False | False |
| packing-midpoint-continuation | 2048 | 1 | 6 | 3.375 [2.567,4.167] | 3.371 [2.553,4.171] | False | False |
| packing-midpoint-continuation | 2048 | 64 | 6 | 4.182 [3.268,4.986] | 4.176 [3.260,5.003] | False | False |
| packing-midpoint-continuation | 2048 | 1152 | 6 | 4.163 [3.529,4.787] | 4.172 [3.533,4.799] | False | False |
| packing-transition | 768 | 1 | 6 | 5.055 [2.975,6.024] | 5.087 [2.975,6.042] | False | False |
| packing-transition | 768 | 64 | 6 | 5.404 [5.012,8.465] | 5.535 [5.033,8.512] | True | False |
| packing-transition | 768 | 1152 | 6 | 5.791 [2.899,7.037] | 5.841 [2.900,7.106] | False | False |
| packing-transition | 2048 | 1 | 6 | 3.477 [2.603,4.232] | 3.483 [2.617,4.234] | False | False |
| packing-transition | 2048 | 64 | 6 | 4.163 [3.284,4.763] | 4.170 [3.293,4.773] | False | False |
| packing-transition | 2048 | 1152 | 6 | 4.149 [3.229,4.676] | 4.159 [3.233,4.684] | False | False |

The2048-row anchor is shown separately for each cohort. Different seeds are not paired across cohorts, R8bursts do not enlarge independent n, and no interpolation or exact transition threshold is inferred. One H100/frozen implementations; the repeated anchor is descriptive. Source hashes and all cohort timing/selection scopes remain in inventory.json.
