# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Profile | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| full_scalar | nvmlDeviceGetClockInfo | 602 | 3.09881e-05 / 0.000108732 | 0 |
| full_scalar | nvmlDeviceGetMemoryInfo | 602 | 0.000129342 / 4.14813 | 22 |
| full_scalar | nvmlDeviceGetPowerUsage | 602 | 3.48445e-05 / 0.00011617 | 0 |
| full_scalar | nvmlDeviceGetTemperature | 602 | 3.5486e-05 / 8.17329e-05 | 0 |
| full_scalar | nvmlDeviceGetUtilizationRates | 602 | 0.000193419 / 0.000267397 | 0 |
| omit_memory_info | nvmlDeviceGetClockInfo | 612 | 3.10154e-05 / 0.000103636 | 0 |
| omit_memory_info | nvmlDeviceGetPowerUsage | 612 | 4.29896e-05 / 0.000136688 | 0 |
| omit_memory_info | nvmlDeviceGetTemperature | 612 | 3.67111e-05 / 0.000112886 | 0 |
| omit_memory_info | nvmlDeviceGetUtilizationRates | 612 | 0.000194463 / 0.0017099 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
