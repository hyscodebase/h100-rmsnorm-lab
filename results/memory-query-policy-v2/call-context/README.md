# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Profile | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| full_scalar | nvmlDeviceGetClockInfo | 179 | 3.1257e-05 / 0.000108732 | 0 |
| full_scalar | nvmlDeviceGetMemoryInfo | 179 | 0.000129234 / 4.14813 | 9 |
| full_scalar | nvmlDeviceGetPowerUsage | 179 | 3.51318e-05 / 0.00011617 | 0 |
| full_scalar | nvmlDeviceGetTemperature | 179 | 3.58322e-05 / 8.17329e-05 | 0 |
| full_scalar | nvmlDeviceGetUtilizationRates | 179 | 0.000190579 / 0.000267397 | 0 |
| omit_memory_info | nvmlDeviceGetClockInfo | 184 | 3.08482e-05 / 0.000103636 | 0 |
| omit_memory_info | nvmlDeviceGetPowerUsage | 184 | 4.2727e-05 / 0.000136688 | 0 |
| omit_memory_info | nvmlDeviceGetTemperature | 184 | 3.62666e-05 / 8.97408e-05 | 0 |
| omit_memory_info | nvmlDeviceGetUtilizationRates | 184 | 0.000194633 / 0.0017099 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
