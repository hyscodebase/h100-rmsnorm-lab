# Same-input, same-output comparison of three RMSNorm implementations

## Material Passport

- Origin Skill: ARS experiment-agent
- Origin Mode: plan, inline implementation by the current root
- Origin Date: 2026-12-02, Asia/Seoul
- Verification Status: UNVERIFIED
- Version Label: three_way_design_v1
- Scope: prospective code experiment design; five local CPU design checks only
- User direction: continue meaningful H100 experiments and retain progress on GitHub, with resumable stopping points

## Experiment Overview

**Question:** Do the same matched triplets produce different 5% performance-component decisions when the original four-physical implementation is compared with two-physical or the qualified fixed-revision C++ implementation?

The completed 512/2048 four-versus-two data motivated this question. The current separate 512/2048 four-versus-C cohort must finish before activation. This design does not infer its final result from partial data. Comparing separately collected studies cannot establish a same-input baseline contrast; the proposed triplets measure all three implementations together.

The primary target is a descriptive decision contrast, not a population hypothesis test: in each pool, report whether all six input ratios exceed 1.05 on both wall and CUDA-event clocks for four/two and four/C. A component disagreement means the first requirement passes and the second fails. Report full-memory coverage and complete composite preference separately. Failure of the 5% requirement does not imply equivalence or prove that C++ is faster.

## Setup and controls

The workload is reset plus fused residual-add/RMSNorm, BF16, width 4096 and 512 active rows. Four full output tensors retain 72 GiB of storage with 2048 rows per slot. One pair is the untimed full-row C++ reference; the other pair is the common timed output for **all three** implementations. This deliberately avoids allocating six output tensors or assigning different output addresses to the timed implementations. Each replay resets the common active prefix from identical immutable source inputs. Validate each implementation separately against the reference over full 2048 rows, including prefix-tail preservation, before and after every period.

This common-output layout is a new design. It is not declared identical to the earlier disjoint-output cohorts. Prefix reset, both unchanged Triton binaries, the same qualified C++ operator/ELF, source/pointer/alias checks, graph topology, at least 4 GiB free headroom and original full-memory sampler need fresh actual qualification. The current native checkout and active GPU study remain untouched during this local design work.

- Plan check: `python3 -B experiments/packing-three-way/design.py`
- CPU checks: `python3 -B -m unittest discover -s experiments/packing-three-way -p 'test_*.py' -q`
- GPU entry command: not implemented in this prospective prototype
- Working folder: repository root
- Current plan dependencies: Python standard library
- Future runtime: the existing qualified H100 stack; no package or driver changes proposed

## Inputs and order

Fresh pilot input 8500 covers 9 implementation/pool conditions with five R8 samples each. Freeze one work count from all nine median CUDA-event times using the original fastest-event 30 s / maximum-wall 90 s projection rule, and publish it before timing. A projection does not guarantee actual period duration.

Fresh inputs 8501–8506 and pools 1/64/1152 give 18 units, each with 6 periods, for 108 periods. For each pool, the first three treatments cover all six permutations exactly once across inputs; each sequence is followed by its reverse. Every treatment appears twice at every period position across the six inputs. Every distinct ordered treatment adjacency appears four times, and each central repeated-treatment adjacency twice. Pool positions are balanced too. These properties do not establish independence of repeated periods.

`design.json` is the prospective literal order and implementation identity record. Registration is false. The preceding current-C summary SHA and publication are intentionally absent until all 18 units / 144 periods close and are published. The completed selection study is bound separately. Source registration, an implementing-root source review and pin, actual Linux CPU/source/build preparation, a positive new pilot and matching timing proof must precede any timing submission.

## Expected outputs and monitoring

Retain closed public-supervisor records, all raw R8 bursts, period clocks, sensor samples including gaps and nulls, output/source/graph/codegen/headroom checks, exact transport/error bytes and source/native/timing pins. Produce all three paired ratios from the same per-backend median of two period rates, with wall and CUDA events separate. A final report, figures and portable offline reconstruction bundle require the whole registered cohort.

Every unit is durable. Monitor only the owned coordinator and durable native output paths, with a 900 s hard unit timeout and 30 s cleanup grace. No failed GPU output is retried automatically, no overlap with another GPU study is allowed, and source/work/native head stay frozen throughout the cohort. A user stop first writes PAUSED, then stops only the exact owned public supervisor if necessary and preserves any partial record.

## Analysis and limits

Keep six matched input triplets per pool. Two serial periods per treatment are technical repeats; no power-derived sample size, population confidence interval or p-value is claimed. Preserve all per-input ratios, the two performance-component booleans, exactness/headroom and original full-memory coverage separately. No initial/slow burst or sensor gap is excluded. The planned within-triplet comparison controls input and output-address differences; it does not isolate a warp, register, cache or HBM mechanism. This is one H100, a fixed stack and synthetic reset-plus-normalization work, without an energy or serving-default claim.
