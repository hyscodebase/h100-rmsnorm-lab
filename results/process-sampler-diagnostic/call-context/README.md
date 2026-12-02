# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Method | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| independent_process | nvmlDeviceGetClockInfo | 1100 | 3.11581e-05 / 0.000132685 | 0 |
| independent_process | nvmlDeviceGetMemoryInfo | 1100 | 0.000131803 / 3.54699 | 44 |
| independent_process | nvmlDeviceGetPowerUsage | 1100 | 3.54699e-05 / 0.00227434 | 0 |
| independent_process | nvmlDeviceGetTemperature | 1100 | 3.56371e-05 / 0.00169662 | 0 |
| independent_process | nvmlDeviceGetUtilizationRates | 1100 | 0.000196695 / 0.00174162 | 0 |
| same_process_thread | nvmlDeviceGetClockInfo | 1092 | 3.1407e-05 / 0.00038136 | 0 |
| same_process_thread | nvmlDeviceGetMemoryInfo | 1092 | 0.000132721 / 4.01701 | 37 |
| same_process_thread | nvmlDeviceGetPowerUsage | 1092 | 3.55258e-05 / 0.000175607 | 0 |
| same_process_thread | nvmlDeviceGetTemperature | 1092 | 3.6303e-05 / 7.49421e-05 | 0 |
| same_process_thread | nvmlDeviceGetUtilizationRates | 1092 | 0.000195772 / 0.00134983 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
