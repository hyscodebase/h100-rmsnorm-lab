# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Profile | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| full_scalar | nvmlDeviceGetClockInfo | 848 | 3.10743e-05 / 0.000108732 | 0 |
| full_scalar | nvmlDeviceGetMemoryInfo | 848 | 0.00012979 / 4.18111 | 29 |
| full_scalar | nvmlDeviceGetPowerUsage | 848 | 3.50052e-05 / 0.00011617 | 0 |
| full_scalar | nvmlDeviceGetTemperature | 848 | 3.56371e-05 / 8.17329e-05 | 0 |
| full_scalar | nvmlDeviceGetUtilizationRates | 848 | 0.00019443 / 0.000309947 | 0 |
| omit_memory_info | nvmlDeviceGetClockInfo | 860 | 3.11635e-05 / 0.000103636 | 0 |
| omit_memory_info | nvmlDeviceGetPowerUsage | 860 | 4.30767e-05 / 0.000136688 | 0 |
| omit_memory_info | nvmlDeviceGetTemperature | 860 | 3.68431e-05 / 0.000122296 | 0 |
| omit_memory_info | nvmlDeviceGetUtilizationRates | 860 | 0.000194888 / 0.0017099 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
