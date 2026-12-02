# Call/trace correspondence and measurement context

Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.

The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.

| Method | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |
| --- | --- | ---: | ---: | ---: |
| independent_process | nvmlDeviceGetClockInfo | 917 | 3.11718e-05 / 0.000132685 | 0 |
| independent_process | nvmlDeviceGetMemoryInfo | 917 | 0.000131527 / 2.83881 | 38 |
| independent_process | nvmlDeviceGetPowerUsage | 917 | 3.54769e-05 / 0.00227434 | 0 |
| independent_process | nvmlDeviceGetTemperature | 917 | 3.56431e-05 / 0.000230993 | 0 |
| independent_process | nvmlDeviceGetUtilizationRates | 917 | 0.000196334 / 0.00129042 | 0 |
| same_process_thread | nvmlDeviceGetClockInfo | 908 | 3.14664e-05 / 0.00038136 | 0 |
| same_process_thread | nvmlDeviceGetMemoryInfo | 908 | 0.000132722 / 4.01701 | 33 |
| same_process_thread | nvmlDeviceGetPowerUsage | 908 | 3.56536e-05 / 0.000175607 | 0 |
| same_process_thread | nvmlDeviceGetTemperature | 908 | 3.63439e-05 / 7.13691e-05 | 0 |
| same_process_thread | nvmlDeviceGetUtilizationRates | 908 | 0.000194845 / 0.00134983 | 0 |

Full initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.
