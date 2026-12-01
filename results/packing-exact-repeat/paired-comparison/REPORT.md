# Paired temporal repeat comparison

State: complete; 18/18 closed matching units. Both clocks within the chosen1% fractional tolerance: 18.

B/A is the ratio of median per-backend calls/second over two periods each. Temporal change is (repeat B/A)/(original B/A)-1. The tolerance is descriptive; it is not a confidence interval or a new adoption rule. Same seed labels are paired repeated inputs, not extra independent samples.

The original scientific protocol,5% criterion, pilot calibration and primary records are unchanged. This cohort reuses the original pilot; its pilot export is provenance, not new calibration GPU work. No energy, hardware-cause or whole-session-utilization inference is made.

| Pool | Seed | Wall change % | CUDA-event change % | Both within1% |
| --- | --- | --- | --- | --- |
| 1 | 7701 | 0.22926 | 0.23976 | True |
| 1 | 7702 | -0.22019 | -0.21906 | True |
| 1 | 7703 | 0.33510 | 0.33228 | True |
| 1 | 7704 | -0.40700 | -0.42226 | True |
| 1 | 7705 | 0.17057 | 0.16923 | True |
| 1 | 7706 | -0.51403 | -0.50403 | True |
| 64 | 7701 | 0.39014 | 0.38496 | True |
| 64 | 7702 | -0.14772 | -0.14993 | True |
| 64 | 7703 | 0.19983 | 0.21177 | True |
| 64 | 7704 | 0.82047 | 0.81104 | True |
| 64 | 7705 | 0.00084 | 0.01398 | True |
| 64 | 7706 | -0.11475 | -0.11662 | True |
| 1152 | 7701 | 0.25821 | 0.24853 | True |
| 1152 | 7702 | -0.22453 | -0.21197 | True |
| 1152 | 7703 | 0.19122 | 0.20641 | True |
| 1152 | 7704 | 0.40740 | 0.39945 | True |
| 1152 | 7705 | 0.09213 | 0.09468 | True |
| 1152 | 7706 | -0.44421 | -0.44736 | True |

Final descriptive criterion: True

Run the original report verifier for source/build/transport/numerical/clock validation, then this analysis with --verify. This additional analyzer rechecks parent raw hashes, original matching proofs and canonical repeat bytes; it does not establish new native execution.
