# Burst-level clock inventory

Post-hoc raw clock envelopes only; serial bursts are not independent samples. No timing exclusion, primary-estimate change, hardware-cause, energy or whole-session-utilization claim.

Closed units:14/18; periods:112; R8 bursts:20328. Every raw burst is listed in bursts.csv. periods.csv lists min/median/nearest-rank95percent/max and time outside recorded burst envelopes. No initial/slow/outlying burst is discarded.

Monotonic host burst envelope minus CUDA-event duration spans different clocks and bookkeeping; it does not isolate a driver or CPU cause. Capture, validation and transport remain outside these measured intervals. Constant allocation does not imply constant active bytes or HBM traffic.
