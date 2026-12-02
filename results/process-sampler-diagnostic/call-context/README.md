# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Method | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| independent_process | nvmlDeviceGetClockInfo | 549 | 3.11383e-05 / 0.000132685 | 0 |
| independent_process | nvmlDeviceGetMemoryInfo | 549 | 0.000131629 / 2.83881 | 27 |
| independent_process | nvmlDeviceGetPowerUsage | 549 | 3.5462e-05 / 0.00227434 | 0 |
| independent_process | nvmlDeviceGetTemperature | 549 | 3.55458e-05 / 0.000230993 | 0 |
| independent_process | nvmlDeviceGetUtilizationRates | 549 | 0.000194987 / 0.000304558 | 0 |
| same_process_thread | nvmlDeviceGetClockInfo | 545 | 3.13981e-05 / 0.00038136 | 0 |
| same_process_thread | nvmlDeviceGetMemoryInfo | 545 | 0.000132302 / 2.69367 | 19 |
| same_process_thread | nvmlDeviceGetPowerUsage | 545 | 3.56492e-05 / 0.000135114 | 0 |
| same_process_thread | nvmlDeviceGetTemperature | 545 | 3.6207e-05 / 7.13691e-05 | 0 |
| same_process_thread | nvmlDeviceGetUtilizationRates | 545 | 0.000193863 / 0.00134983 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
