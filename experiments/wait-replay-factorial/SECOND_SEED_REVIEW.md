# Automated model review: timing seed 6402

This is a narrow automated-model review, not human review. It covers only the
second complete timing seed, 6402; it is not a study-level conclusion.

## Evidence and validation

- Registered controller source: `67a4f8a0fa05a1b6f03451c67e30b89bc9267831`.
- Data publication commit: `9a767d33fbc2bd73a8afd6aa82079103e61c90a6`.
- At this review snapshot, the four seed-6402 raw timing records and reviewed
  report exports were byte-identical to that data commit.
- `report.audit()` passed: 12 closed units, 4 qualifications, 8 timings,
  2/4 complete arm sets, 8 timing units missing, and no failed units. It
  validated the source and prior-selection provenance, arm-matched
  qualification payloads from separate seed 6400, matched timing input/binary
  identities, numerical gates,
  and report arithmetic.
- Independently, all four records report successful numerical gates, the
  expected 3,328 × 4,096 workload, the 67a4 controller and historical 86988d5
  workload. The qualification hashes match the canonical seed-6400
  qualification results for each arm. A/C request timed nonblocking end events;
  B/D request timed blocking end events. All requests are non-interprocess.

The recorded profile is `window_only`; burst CPU and burst stages remain null.
Each arm has eight diagnostic windows, with warmup and measured windows bound
to their scientific blocks. Envelope duplicates, integer clock deltas, inner
window/burst containment, outer-envelope nesting, and native-call identity
checks passed. All four measured periods per arm met the 60-second minimum;
warmups met the 1-second minimum.

## Actual R-dependent work

Each period's graph count and normalized rows were checked against its actual
burst list: `graphs = bursts × 8 × R` and
`normalized rows = bursts × 8 × R × 32 × 3,328`. CUDA-event totals equal the
sum of the burst event durations. R32 arms A/B recorded 20 bursts per period.
R8 arms C/D recorded 77–79 bursts, so denominators use their actual completed
work rather than assuming the R32 burst count.

| Arm | R | Per-period burst counts in recorded order | Normalized rows, split | Normalized rows, fused |
|---|---:|---|---:|---:|
| A | 32 | 20, 20, 20, 20 | 1,090,519,040 | 1,090,519,040 |
| B | 32 | 20, 20, 20, 20 | 1,090,519,040 | 1,090,519,040 |
| C | 8 | 77, 79, 79, 78 | 1,056,440,320 | 1,076,887,552 |
| D | 8 | 77, 78, 78, 77 | 1,049,624,576 | 1,063,256,064 |

## Seed-level recomputation

Calling-thread CPU per row is total inner-window thread CPU divided by the
actual normalized rows across the backend's two measured periods. Wall and
CUDA-event rates are medians of the two measured period rates. D/A compares
selected-R blocking with R32 spin. The interaction is
`(Y_D − Y_C) − (Y_B − Y_A)` in CPU ns per normalized row.

| Backend | A CPU ns/row | B | C | D | D/A CPU | D/A wall | D/A event | Interaction ns/row | Seed criteria |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Split | 114.601379 | 86.055165 | 114.217743 | 1.797853 | 0.015688 | 0.999614 | 1.000341 | −83.873676 | Pass |
| Fused | 112.657208 | 84.686469 | 112.298326 | 1.760405 | 0.015626 | 0.997741 | 0.998467 | −82.567182 | Pass |

These raw recomputations match `arm-rates.csv`, `primary.csv`, and
`factorial.csv` within `1e-12`. Both backends meet the seed-level bars
D/A CPU ≤ 0.50 and wall/event ratios ≥ 0.99. This result applies only to seed
6402. The campaign remains collecting, with two of four seed sets complete;
the overall outcome is pending.
