# P1 current-C versus four-physical candidate: field83 energy comparison

State: **energy_inconclusive**. Closed qualified pilot: 1/1; successful held-out units: 0/6; admitted periods: 0/24; all retained period observations: 1.

A is unchanged current C and B is the independently qualified four-physical candidate. This is one H100, P1, BF16 2048x4096, 1152 reset-plus-normalization pairs per graph and fixed R8 work, with four output pools totaling 72 GiB. It is not isolated operator or serving-engine energy.

The primary energy is the device-wide cumulative NVML field83 mJ delta. Each seed uses sum joules / sum actual normalized rows over its two periods per backend. The chosen criterion requires wall and CUDA-event B/A >=0.995 and a conservative sensitivity saving >=1.5% in all six seeds, exact outputs and frozen headroom.

The sensitivity calculation assumes 1000 W for timestamp-boundary padding: 1-(B upper J/row)/(A lower J/row). This is an explicit sensitivity assumption, not a sensor accuracy guarantee or physical integration bound. Raw field timestamps, API envelopes, clock sandwiches and before/after process inventories are preserved separately. Resource snapshots are point observations, not continuous utilization or power averages.

| Seed | Complete | Wall B/A | CUDA B/A | Gross energy saving | Sensitivity saving lower |
|---:|---|---:|---:|---:|---:|
| 7301 | False | pending | pending | pending | pending |
| 7302 | False | pending | pending | pending | pending |
| 7303 | False | pending | pending | pending | pending |
| 7304 | False | pending | pending | pending | pending |
| 7305 | False | pending | pending | pending | pending |
| 7306 | False | pending | pending | pending | pending |

Missing, numerical-negative, energy-inconclusive and transport-uncertain observations remain visible. An inconclusive counter/process/timestamp result stops the queue without an automatic retry. Completed burst work in stopped units is counted separately from admitted primary energy; no zero-GPU-call claim is inferred from a missing checkpoint. No independent sample, confidence interval, measured DRAM bandwidth or cross-study causal warp claim is made.
