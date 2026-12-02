# Same-output three-backend RMSNorm comparison at 2048 active rows

## Material Passport

- Origin Skill: ARS experiment-agent
- Origin Mode: continuation from a reviewed, completed 512-row cohort
- Origin Date: 2026-12-03, Asia/Seoul
- Verification Status: UNVERIFIED
- Version Label: same_output_2048_three_backend_v1
- Scope: prospective 2048-row cohort; no new H100 timing collected
- Registration issue: https://github.com/hyscodebase/h100-rmsnorm-lab/issues/142

## Research question

Does the same-input, same-output four/two/C++ decision contrast observed at 512 active rows persist when 2048 rows are timed?

The completed held-out 512-row cohort found that four physical warps met the preregistered 5% throughput component versus two physical warps in all three pools, while four physical warps did not meet it versus the qualified C++ implementation in any pool. Previous 2048-row comparisons used separate cohorts. This follow-up will time the three implementations in the same fresh 2048-row input/pool units.

The cross-row comparison is descriptive: keep the completed 512-row dataset separate, compare each pool's decision booleans, and do not pool periods or claim a repeated-measures test across campaigns. Failure to meet 5% does not prove equivalence or show that C++ is faster.

## Registered workload and controls

- Reset plus fused residual-add/RMSNorm, BF16, width 4096, 2048 active rows.
- Qualified fixed-revision vLLM C++ operator and the original qualified four- and two-physical Triton binaries.
- The three timed implementations use one common pair of output addresses. A separate C++ reference pair is untimed.
- Four output buffers retain 72 GiB plus 36 MiB for one BF16 sentinel row after every output slot. The admission check requires this registered storage plus a 4 GiB reserve and 128 MiB safety margin before allocation; no pool shrinking is allowed.
- Check the full 2048-row normalized and residual outputs bitwise against the C++ reference before and after each period. Also run the 512-row prefix path to verify preservation of the remaining 1536 rows. Check every sentinel row after each replay. The sentinel detects writes into the immediately adjacent guard row; it is not a substitute for a memory sanitizer.
- Pools: 1, 64, and 1152. The original one-second NVML thread sampler and its coverage rules remain unchanged. Missing values and gaps stay explicit.

## Inputs, order, and decision rule

Fresh pilot seed 8600 covers all nine implementation/pool conditions, with five R8 timing samples each. Derive one replay-burst count using the original rule: target 30 seconds at the fastest condition's median CUDA-event rate, and reject if any condition projects beyond 90 seconds of wall time. Publish the positive pilot-derived TIMING_PIN before held-out timing.

Held-out seeds 8601–8606 and pools 1/64/1152 yield 18 units and 108 periods. Each pool receives all six first-half permutations once; each sequence is followed by its reverse. Backend and pool positions remain balanced. Repeated periods are technical repeats, not independent samples.

For each pool, decide four/two and four/C++ separately. A performance component passes only when all six per-input median throughput ratios are at least 1.05 on both wall and CUDA-event clocks. Report correctness, headroom, and full-memory telemetry coverage separately from this component.

## Admission, execution, and resumption

No H100 pilot or held-out timing runs while the plan is unregistered. After source review and merge, register the source pin, bind its publication commit, synchronize that exact source to the H100 checkout, and pass the host CPU/source/build admission. Run only the fresh pilot first; a positive pilot and a published timing pin are required before any held-out unit.

The coordinator submits one unit at a time under the shared GPU lock. Each unit has a 900-second deadline plus 30 seconds for cleanup. Accepted closed units can be resumed. Partial or uncertain attempts are retained and block automatic retry. The source, host checkout, native extension, and work count remain frozen for the cohort.

Commands after registration:

```bash
python3 -B experiments/packing-three-way-2048/cli.py dryrun
python3 -B experiments/packing-three-way-2048/campaign.py pilot --config .lab/packing-three-way-2048/campaign-config.json
python3 -B analysis/packing-three-way-2048/publish.py pilot --config .lab/packing-three-way-2048/campaign-config.json
# Publish and merge a PR containing the closed pilot bundle; wait until it is on origin/main.
python3 -B analysis/packing-three-way-2048/pin_timing.py --pilot-record results/packing-three-way-2048/pilot/record.json
# Publish and merge a PR containing TIMING_PIN.json; timing must wait for that main commit.
python3 -B experiments/packing-three-way-2048/campaign.py timing --config .lab/packing-three-way-2048/campaign-config.json
python3 -B analysis/packing-three-way-2048/publish.py timing --config .lab/packing-three-way-2048/campaign-config.json
python3 -B analysis/packing-three-way-2048/report.py
# Publish and merge a final PR with the closed timing records and reconstructed report.
```

Use the coordinator's accepted-unit state to resume; never start a second H100 job while a unit is active.

## Analysis limits

Six matched inputs support descriptive ratios only. No population confidence intervals, p-values, energy claims, hardware-counter claims, isolated warp/register/cache/HBM mechanism, serving-default recommendation, or universal row threshold. This covers one H100, a fixed software/build stack, and synthetic reset-plus-normalization work. The DRAM/L2 counter question remains separately tracked in issue #36; this plan does not query counters or change profiling permissions.
