# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Profile | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| full_scalar | nvmlDeviceGetClockInfo | 1087 | 3.10158e-05 / 0.000108732 | 0 |
| full_scalar | nvmlDeviceGetMemoryInfo | 1087 | 0.00012973 / 4.18111 | 39 |
| full_scalar | nvmlDeviceGetPowerUsage | 1087 | 3.49963e-05 / 0.00011617 | 0 |
| full_scalar | nvmlDeviceGetTemperature | 1087 | 3.55709e-05 / 8.17329e-05 | 0 |
| full_scalar | nvmlDeviceGetUtilizationRates | 1087 | 0.000194332 / 0.000309947 | 0 |
| omit_memory_info | nvmlDeviceGetClockInfo | 1104 | 3.10796e-05 / 0.000103636 | 0 |
| omit_memory_info | nvmlDeviceGetPowerUsage | 1104 | 4.30206e-05 / 0.000136688 | 0 |
| omit_memory_info | nvmlDeviceGetTemperature | 1104 | 3.6746e-05 / 0.000122296 | 0 |
| omit_memory_info | nvmlDeviceGetUtilizationRates | 1104 | 0.000194898 / 0.0127502 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
