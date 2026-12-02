# Independent 18-seed replication of the 2048-row three-backend RMSNorm cohort

## Material passport

- Origin: follow-up selected from the completed 2048-row same-output result
- Study ID: `same-output-2048-three-backend-independent-replication-20261203`
- Registration issue: https://github.com/hyscodebase/h100-rmsnorm-lab/issues/155
- Status: prospective design only; no pilot or timing for this cohort has run
- User window: approximately five hours, checkpointed one unit at a time

## Research question

The prior six-seed 2048-row cohort found median four-vs-two throughput ratios of +3.56/+3.56%, +4.13/+4.14%, and +4.16/+4.17% (wall/CUDA for pools 1/64/1152). No seed met the 5% component on both clocks. This independent cohort asks whether that descriptive result persists across 18 fresh inputs on the same pinned stack. It is a replication cohort; do not pool its periods or inputs with the prior six-seed cohort.

## Registered workload and controls

- BF16 reset plus fused residual-add/RMSNorm; width 4096; 2048 active rows.
- Same qualified fixed-revision C++ operator and original qualified four- and two-physical Triton binaries.
- All three timed implementations use the same ordered output pair; a separate C++ reference pair is untimed.
- Four BF16 output tensors retain 72 GiB plus 36 MiB of guard rows. Require at least 4 GiB of free memory before timing; never shrink the allocation.
- Verify full output, residual, tail, guard rows, source/graph identities and memory headroom before/after each period.
- Preserve per-period NVML reads, nulls, timestamp gaps and edge coverage. Sensor completeness is reported separately; no gap is silently filled.

## Inputs, order, and decision rules

- Fresh pilot seed 9700: nine backend/pool conditions, five R8 samples per condition. Derive one burst count using the existing rule (30 seconds at the fastest condition; every projected wall duration no more than 90 seconds). Publish a positive timing pin before held-out timing.
- Fresh timing seeds 9701–9718 across pools 1, 64 and 1152: 54 units and 324 periods. Each unit contains two periods per backend.
- For every pool, each of the six backend order permutations appears three times; each sequence is followed by its reverse. The six pool orders also repeat three times, balancing pool position.
- Four-vs-two and four-vs-C++ decisions are separate. The 5% component passes only if every one of the 18 fresh inputs reaches 1.05 on both wall and CUDA-event clocks. Report all per-input ratios plus median and range; no post-hoc exclusions.
- Keep the prior 2048-row summary as selection evidence only, not as a replication observation. No p-values, population confidence intervals, equivalence, universal threshold, winner, energy or hardware-counter mechanism claim.

## Admission and resumption

No H100 allocation until issue #155 and this source/runtime design are reviewed and merged, source-pinned, and bound to their publication commit; the H100 checkout passes CPU/source/build admission; seed 9700 qualifies; and the pilot-derived timing pin is published. Use the existing shared per-user GPU lock and one bounded unit at a time. Invoke the coordinator with `--max-units 1` so it exits after each newly accepted checkpoint; the next invocation skips completed units. Preserve failed, partial and ambiguous attempts. Resume only from accepted closed checkpoints; never auto-retry. Stop at the authorized five-hour boundary, retaining a resumable point if all 54 units do not fit.

## Estimate

The first 18-unit cohort spanned about 69 minutes from first start to final completion. Linear scaling suggests roughly 3.4 hours for 54 units, before setup, pilot and publication overhead. This is a planning estimate, not a promised duration. If queueing, runtime or the five-hour cutoff prevents completion, publish the actual checkpoint and resume later.
