# Same-input, same-output comparison of three RMSNorm implementations

## Material Passport

- Origin Skill: ARS experiment-agent
- Origin Mode: plan, inline implementation by the current root
- Origin Date: 2026-12-02, Asia/Seoul
- Verification Status: UNVERIFIED
- Version Label: three_way_design_v1
- Scope: prospective source/runtime implementation; registration pending and H100 results not yet collected
- User direction: continue meaningful H100 experiments and retain progress on GitHub, with resumable stopping points

## Experiment Overview

**Question:** Do the same matched triplets produce different 5% performance-component decisions when the original four-physical implementation is compared with two-physical or the qualified fixed-revision C++ implementation?

The completed 512/2048 four-versus-two and four-versus-C data motivated this question. The 18-input/144-period current-C cohort is closed and merged in PR #122. This study measures all three implementations on the same fresh matched inputs; it does not infer its answer by comparing separate cohorts.

The primary target is a descriptive decision contrast, not a population hypothesis test: in each pool, report whether all six input ratios meet or exceed 1.05 on both wall and CUDA-event clocks for four/two and four/C. A component disagreement means the first requirement passes and the second fails. Report full-memory coverage and complete composite preference separately. Failure of the 5% requirement does not imply equivalence or prove that C++ is faster.

## Setup and controls

The workload is reset plus fused residual-add/RMSNorm, BF16, width 4096 and 512 active rows. Four full output tensors retain 72 GiB of storage with 2048 rows per slot. One pair is the untimed full-row C++ reference; the other pair is the common timed output for **all three** implementations. This deliberately avoids allocating six output tensors or assigning different output addresses to the timed implementations. Each replay resets the common active prefix from identical immutable source inputs. Validate each implementation separately against the reference over full 2048 rows, including prefix-tail preservation, before and after every period.

This common-output layout is a new design. It is not declared identical to the earlier disjoint-output cohorts. Prefix reset, both unchanged Triton binaries, the same qualified C++ operator/ELF, source/pointer/alias checks, graph topology, at least 4 GiB free headroom, and the original full-memory sampler all receive fresh qualification before any held-out timing unit.

- Design display: `python3 -B experiments/packing-three-way/cli.py dryrun` (never queries the GPU)
- Source registration: `python3 -B analysis/packing-three-way/register.py prepare`, followed by a source-pin publication commit and `bind-publication`
- Fresh pilot: `python3 -B experiments/packing-three-way/campaign.py pilot --config .lab/packing-three-way/campaign-config.json`
- Held-out timing: `python3 -B experiments/packing-three-way/campaign.py timing --config .lab/packing-three-way/campaign-config.json` (only after a positive published pilot pin)
- Working folder: repository root
- Current plan dependencies: Python standard library
- Future runtime: the existing qualified H100 stack; no package or driver changes proposed

## Inputs and order

Fresh pilot input 8500 covers 9 implementation/pool conditions with five R8 samples each. Freeze one work count from all nine median CUDA-event times using the original fastest-event 30 s / maximum-wall 90 s projection rule, and publish it before timing. A projection does not guarantee actual period duration.

Fresh inputs 8501–8506 and pools 1/64/1152 give 18 units, each with 6 periods, for 108 periods. For each pool, the first three treatments cover all six permutations exactly once across inputs; each sequence is followed by its reverse. Every treatment appears twice at every period position across the six inputs. Every distinct ordered treatment adjacency appears four times, and each central repeated-treatment adjacency twice. Pool positions are balanced too. These properties do not establish independence of repeated periods.

`design.json` is the literal order and implementation identity record. It remains `registered: false` in this source PR, so neither the runner nor campaign can allocate a GPU. After this implementation is published and reviewed, `register.py` binds the completed parent and both original qualification packages, then pins every runtime/controller byte. The H100 host repeats CPU/source/build admission and a positive nine-condition pilot; the pilot's timing pin must be published before any held-out timing submission.

## Execution and resumability

The local campaign sends one bounded unit at a time to the H100 host. The remote public supervisor holds the shared GPU lock from launch through worker teardown, writes an atomic checkpoint after each sample/period, and has a 900-second unit limit plus a 30-second cleanup allowance. The local coordinator stores the exact request, SSH bytes, transport tar, supervisor logs, records, and compiled artifacts. It resumes only from accepted closed units. Any ambiguous or partial attempt is retained and blocks automatic retry.

The runtime allocates exactly four full 18 GiB BF16 output tensors. It refuses before allocation unless at least 72 GiB plus a 4 GiB reserve and 128 MiB margin are free; it never shrinks the pool. The first pilot validates all nine backend/pool capture conditions, full-row outputs, tails, original code identities, and actual graph metadata.

## Expected outputs and monitoring

Retain closed public-supervisor records, all raw R8 bursts, period clocks, sensor samples including gaps and nulls, output/source/graph/codegen/headroom checks, exact transport/error bytes and source/native/timing pins. Produce all three paired ratios from the same per-backend median of two period rates, with wall and CUDA events separate. A final report, figures and portable offline reconstruction bundle require the whole registered cohort.

Every unit is durable. The period record preserves one-second NVML observations with gaps and nulls, plus free memory before each timed period and after validation. No failed GPU output is retried automatically, and the shared host lock prevents overlap with another registered GPU study. A user stop preserves the last closed unit and any partial supervisor record; resume begins at the next accepted unit.

## Analysis and limits

Keep six matched input triplets per pool. Two serial periods per treatment are technical repeats; no power-derived sample size, population confidence interval or p-value is claimed. Preserve all per-input ratios, the two performance-component booleans, exactness/headroom and original full-memory coverage separately. No initial/slow burst or sensor gap is excluded. The planned within-triplet comparison controls input and output-address differences; it does not isolate a warp, register, cache or HBM mechanism. This is one H100, a fixed stack and synthetic reset-plus-normalization work, without an energy or serving-default claim.
