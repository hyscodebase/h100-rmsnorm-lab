# Automated model audit: first timing seed only

This is a narrow, automated-model review of the first complete timing seed,
6401. It is not human review and does not establish the study-level outcome.

## Evidence and scope

- Registered controller source: `67a4f8a0fa05a1b6f03451c67e30b89bc9267831`.
- Audited data publication: `a2d11f15d6f4902923a746aa7fd656199879f10c`.
- The four seed-6401 raw records and the reviewed `units.csv`, `arm-rates.csv`,
  `primary.csv`, `factorial.csv`, `summary.json`, and `source-pin.json` are
  byte-identical to the audited data commit.
- The CPU scope is the historical `collect_window` invocation, including native
  burst execution and between-burst collector bookkeeping. Per-burst CPU and
  stages are null because they were not collected.
- The run is in `collecting` state: 4/16 timing units, 4/4 qualifications,
  1/4 complete arm sets, 12 timing units missing, and no failed units. All
  conclusions below apply only to seed 6401.

## Raw-work audit

All four arms contain four measured windows and four warmups. Each diagnostic
window's scientific timing and CPU-envelope fields match its corresponding
scientific block. Integer wall/thread/process clock deltas, inner and outer
nesting, containment of the scientific window and bursts, and native-call
identity checks passed. Measured windows exceeded the 60-second minimum;
warmups exceeded the 1-second minimum because each finishes a whole burst.

Work counts were reconstructed from each period's actual burst list and its
arm's registered replay count. R32 periods had 20 bursts; R8 periods had 77–79
bursts. Every period's attempted and completed graph counts equal
`bursts × 8 streams × R`, and normalized rows equal
`bursts × 8 × R × 32 pairs × 3,328 rows`.

| Arm | R | Backend / round / position | Bursts | Graphs | Normalized rows |
|---|---:|---|---:|---:|---:|
| A | 32 | fused / 0 / 0 | 20 | 5,120 | 545,259,520 |
| A | 32 | split / 0 / 1 | 20 | 5,120 | 545,259,520 |
| A | 32 | split / 1 / 0 | 20 | 5,120 | 545,259,520 |
| A | 32 | fused / 1 / 1 | 20 | 5,120 | 545,259,520 |
| B | 32 | fused / 0 / 0 | 20 | 5,120 | 545,259,520 |
| B | 32 | split / 0 / 1 | 20 | 5,120 | 545,259,520 |
| B | 32 | split / 1 / 0 | 20 | 5,120 | 545,259,520 |
| B | 32 | fused / 1 / 1 | 20 | 5,120 | 545,259,520 |
| C | 8 | fused / 0 / 0 | 79 | 5,056 | 538,443,776 |
| C | 8 | split / 0 / 1 | 78 | 4,992 | 531,628,032 |
| C | 8 | split / 1 / 0 | 77 | 4,928 | 524,812,288 |
| C | 8 | fused / 1 / 1 | 78 | 4,992 | 531,628,032 |
| D | 8 | fused / 0 / 0 | 79 | 5,056 | 538,443,776 |
| D | 8 | split / 0 / 1 | 77 | 4,928 | 524,812,288 |
| D | 8 | split / 1 / 0 | 77 | 4,928 | 524,812,288 |
| D | 8 | fused / 1 / 1 | 78 | 4,992 | 531,628,032 |

Raw CUDA-event block totals equal the sum of their constituent burst event
durations. Work was calculated using each period's actual count; the 20-burst
count applies only to R32, not R8.

## Seed 6401 outcomes

Calling-thread CPU is total inner-window thread CPU divided by actual
normalized rows across the backend's two measured periods. Wall and CUDA-event
rates are medians of the two measured period rates. Ratios compare D with A.
The interaction is `(Y_D − Y_C) − (Y_B − Y_A)` in thread CPU ns per row.

| Backend | A CPU ns/row | B | C | D | D/A CPU | D/A wall | D/A event | Interaction ns/row | Seed criteria |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Split | 114.240063 | 85.972783 | 114.456807 | 2.005964 | 0.017559 | 0.994562 | 0.995300 | −84.183563 | Pass |
| Fused | 112.127347 | 84.423967 | 112.720423 | 2.043806 | 0.018228 | 0.995969 | 0.996717 | −82.973237 | Pass |

For this seed, both backends meet D/A CPU ≤ 0.50 and wall/event rate ratios ≥
0.99. These are seed-level comparisons, not a study decision. The three
remaining timing seed sets are incomplete, so the overall result remains
pending.

The report audit also verified arm-matched qualification records using the
separate qualification seed 6400, seed-matched timing input fingerprints,
selected-R/source provenance, constructor requests, numerical
gates, unit receipts, and data-export arithmetic. Device telemetry for the
current timing records covers 16 measured periods with 935 in-period samples;
median GPU busy was 100%, median power was 698.287 W, and the maximum query gap
was 3.275 seconds. These are telemetry observations, not CPU measurements or
causal attribution.

## Separate plotting-code review

The offline plotting guard refused the current partial dataset before creating
output. The plot's arithmetic and labels preserve all four arms, both backends,
all four seeds, the whole-window CPU scope, and the descriptive interaction.
It makes no confidence-interval or independent-device claim. A minor
`log_scale_reason` provenance issue found during review was corrected in
`7909a594277bd9539c4bde230b12a2e8c600c52a` with axis-specific conditional
reasons. No real figure was generated from partial data.
