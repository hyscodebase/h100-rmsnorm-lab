# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Profile | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| full_scalar | nvmlDeviceGetClockInfo | 58 | 3.11199e-05 / 0.000108732 | 0 |
| full_scalar | nvmlDeviceGetMemoryInfo | 58 | 0.00012854 / 4.14813 | 3 |
| full_scalar | nvmlDeviceGetPowerUsage | 58 | 3.49942e-05 / 8.87769e-05 | 0 |
| full_scalar | nvmlDeviceGetTemperature | 58 | 3.55649e-05 / 4.15309e-05 | 0 |
| full_scalar | nvmlDeviceGetUtilizationRates | 58 | 0.000192688 / 0.000267397 | 0 |
| omit_memory_info | nvmlDeviceGetClockInfo | 60 | 3.10489e-05 / 3.25469e-05 | 0 |
| omit_memory_info | nvmlDeviceGetPowerUsage | 60 | 4.28932e-05 / 6.76727e-05 | 0 |
| omit_memory_info | nvmlDeviceGetTemperature | 60 | 3.62953e-05 / 4.13307e-05 | 0 |
| omit_memory_info | nvmlDeviceGetUtilizationRates | 60 | 0.000194347 / 0.000219775 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
