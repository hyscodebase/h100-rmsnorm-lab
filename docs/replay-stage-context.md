# Descriptive replay-stage context

## Evidence boundary

This is a descriptive analysis of the completed replay-strategy data, not a new
experiment or a causal attribution. The 18 timing records are byte-identical
to the immutable results publication `e42a215c1ef13e92616a94ae8d30d68ac6d2784f`.
They were produced by controller `9a50b122c4c4103add0bb058f26e3814b30c383f`
from workload source `86988d5a23eba930d29f92610b1b46c10fff9508`; the stage
instrumentation is `b233e92c1adfd95905c7e3cee84623ef7d4253e2`.

I recomputed these aggregates from the raw records' measured-window traces for
seeds 6301–6303. Warmups and qualification probes are excluded. For each
shape/R/backend group, each stage fraction is the sum of that stage's wall
interval divided by the sum of instrumented call-wall intervals over all
measured calls in the three seeds. Thread CPU is the sum of the recorded
per-call thread CPU deltas over those calls. The replay report independently
checks that the stage intervals partition each call. Values are grouped by the
registered backend names `split` and `fused`.

The ordered stage percentages below are **prefix / begin-record / enqueue /
end-record / synchronize / elapsed-query / suffix**. `Begin-record` and
`end-record` are event-record calls; there is no separately measured `join`
stage. The percentages describe host-call wall spans. They are not per-stage
CPU measurements.

| Rows | R | Backend | Measured calls | Actual normalized rows | Total thread CPU (s) | CPU (ns / row) | Stage wall fractions (%) in the order above |
|---:|---:|---|---:|---:|---:|---:|---|
| 1,536 | 1 | split | 3,251 | 1,278,345,216 | 2.975 | 2.327 | 0.031 / 0.060 / 1.621 / 0.030 / 98.033 / 0.099 / 0.126 |
| 1,536 | 1 | fused | 3,296 | 1,296,039,936 | 3.100 | 2.392 | 0.033 / 0.065 / 1.675 / 0.031 / 97.953 / 0.107 / 0.136 |
| 1,536 | 8 | split | 410 | 1,289,748,480 | 1.353 | 1.049 | 0.004 / 0.008 / 0.880 / 0.003 / 99.074 / 0.014 / 0.017 |
| 1,536 | 8 | fused | 420 | 1,321,205,760 | 1.395 | 1.056 | 0.004 / 0.008 / 0.904 / 0.003 / 99.049 / 0.014 / 0.018 |
| 1,536 | 32 | split | 105 | 1,321,205,760 | 0.802 | 0.607 | 0.001 / 0.002 / 0.528 / 0.001 / 99.460 / 0.003 / 0.004 |
| 1,536 | 32 | fused | 108 | 1,358,954,496 | 0.816 | 0.600 | 0.001 / 0.002 / 0.533 / 0.001 / 99.455 / 0.004 / 0.005 |
| 3,328 | 1 | split | 1,469 | 1,251,540,992 | 4.405 | 3.520 | 0.013 / 0.026 / 2.874 / 0.011 / 96.983 / 0.041 / 0.052 |
| 3,328 | 1 | fused | 1,499 | 1,277,100,032 | 4.498 | 3.522 | 0.013 / 0.026 / 2.933 / 0.011 / 96.921 / 0.042 / 0.054 |
| 3,328 | 8 | split | 186 | 1,267,728,384 | 2.402 | 1.894 | 0.002 / 0.003 / 1.632 / 0.001 / 98.351 / 0.005 / 0.006 |
| 3,328 | 8 | fused | 192 | 1,308,622,848 | 2.406 | 1.839 | 0.002 / 0.003 / 1.614 / 0.001 / 98.369 / 0.005 / 0.006 |
| 3,328 | 32 | split | 48 | 1,308,622,848 | 112.638 | 86.074 | 0.000 / 0.001 / 75.097 / 0.000 / 24.898 / 0.001 / 0.002 |
| 3,328 | 32 | fused | 48 | 1,308,622,848 | 110.574 | 84.496 | 0.000 / 0.001 / 75.089 / 0.000 / 24.906 / 0.001 / 0.002 |

The total CPU and CPU-per-row values come from the same calls; the normalized
row denominator is the actual completed work, so the CPU-per-row column
accounts for period overshoot. Rebuild and verify the derived exports with
`python3 experiments/host-stage-context/context.py` and
`python3 experiments/host-stage-context/context.py --verify`. The script writes
only `results/host-stage-context/`, whose `source-hashes.json` binds the 18 raw
records to e42 and whose `SHA256SUMS` inventories the derived outputs.

## Descriptive pattern and limits

At 3,328 rows, R32 has much larger aggregate measured-burst thread CPU than
R1/R8 in both backends, and enqueue accounts for about 75.1% of its instrumented
call-wall time. The earlier replay-strategy study used blocking timed end-event
requests for every R. At that shape, enqueue accounts for about 1.6%–2.9% at R1/R8.
At 1,536 rows, R32 aggregate thread CPU is about 0.80 seconds per backend and
enqueue is about 0.53%; synchronization is about 99.5% of call-wall time. This
is a descriptive coincidence between the high R32 thread-CPU totals and a
large enqueue-wall fraction for the larger shape. It does not establish that
enqueue consumed that CPU: CPU was recorded only for the whole burst call,
not split across stages. Synchronization wall time can include device work and
other delays; the records do not identify a driver or scheduler cause.

R changes burst calls per normalized row, grouping, queue trajectory, and
control-event/synchronization frequency together; graph-launch calls per
normalized row remain constant. These results cover the two recorded
shapes, the tested H100/software stack, and three seeds. They do not identify
queue depth independently, generalize to other workloads/devices, or replace
the separate prospective wait-policy × replay factorial. No measurements from
that ongoing factorial are used here.
