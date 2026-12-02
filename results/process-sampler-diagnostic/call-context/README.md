# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Method | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| independent_process | nvmlDeviceGetClockInfo | 428 | 3.118e-05 / 0.000132685 | 0 |
| independent_process | nvmlDeviceGetMemoryInfo | 428 | 0.00013172 / 2.62385 | 21 |
| independent_process | nvmlDeviceGetPowerUsage | 428 | 3.54652e-05 / 9.7326e-05 | 0 |
| independent_process | nvmlDeviceGetTemperature | 428 | 3.55339e-05 / 0.000230993 | 0 |
| independent_process | nvmlDeviceGetUtilizationRates | 428 | 0.000194608 / 0.000304558 | 0 |
| same_process_thread | nvmlDeviceGetClockInfo | 426 | 3.15006e-05 / 6.9031e-05 | 0 |
| same_process_thread | nvmlDeviceGetMemoryInfo | 426 | 0.000132277 / 2.69367 | 15 |
| same_process_thread | nvmlDeviceGetPowerUsage | 426 | 3.58648e-05 / 0.000135114 | 0 |
| same_process_thread | nvmlDeviceGetTemperature | 426 | 3.64291e-05 / 7.13691e-05 | 0 |
| same_process_thread | nvmlDeviceGetUtilizationRates | 426 | 0.000193267 / 0.00134983 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
