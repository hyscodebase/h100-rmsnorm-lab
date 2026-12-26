# H100 RMSNorm Lab

How does RMSNorm latency change with row count, hidden width, and the choice of kernel? This repository compares Triton and PyTorch on NVIDIA H100 GPUs and tracks follow-up measurements in vLLM.

[Findings](#findings) · [Reproduce on a GPU](#reproduce-on-a-gpu) · [Measurement method](#kernel-and-measurement) · [Recheck recorded runs on CPU](#recheck-measurements-with-their-original-runner)

**Start with the shape.** At one row and width 4,096, the eight-warp Triton kernel measured 1.82–1.83 µs across two runs, about 14% below compiled PyTorch latency. At 1,024 rows and width 8,192, compiled PyTorch was faster than both custom kernels. The application study below measures end-to-end throughput separately.

**[Research report (한국어 PDF, 26쪽)](output/pdf/H100_RMSNorm_연구누적기록.pdf)** · [12/1 packing supplement (한국어 PDF, 10쪽)](output/pdf/H100_20261201_패킹비교_재현성_보충보고서.pdf) · [2048-row three-way supplement (PDF, Dec 3)](output/pdf/H100_20261203_2048row_three_way_supplement.pdf)

**December 4 · vLLM 0.34.0 application study.** At 512 requests, routing the original fused residual RMSNorm through the experiment wrapper changed median eager throughput by -3.14% / -3.15% on Qwen3-8B / Mistral-7B. The routed Triton candidate changed throughput versus the original provider by -6.50% / -5.68% in eager and +0.05% / +0.18% with full decode graph replay. All 48 registered primary comparisons completed. The time-limited collection closed with 74 complete comparisons. [Results and uncertainty](results/rmsnorm-three-way-20261204/REPORT.md) · [Per-generation timings](results/rmsnorm-three-way-20261204/repeats.csv) · [Study protocol](experiments/qwen3-modern/THREE_WAY.md)

<details>
<summary>Experiment log, comparison plots, and reproduction archives</summary>

[Latest paired current-C evidence (ZIP)](output/bundles/packing-current-c-rows-complete.zip) · [Earlier two-warp/current-C evidence (ZIP)](output/bundles/two-physical-current-c-reproduction.zip) · [Direct packing evidence (ZIP)](output/bundles/four-two-packing-reproduction.zip) · [Earlier projection measurements (ZIP)](https://raw.githubusercontent.com/hyscodebase/h100-rmsnorm-lab/aaffbb6b293428971856e3cf327930b6205b340a/results/vram-scaling/session-data.zip)

**New held-out 512-row three-way comparison (Dec 2):** Completed **18/18 matched units and 108/108 timing periods** across six seeds and pools 1 / 64 / 1152. Four physical warps met the preregistered 5% throughput criterion against two physical warps in all three pools, but did not meet it against the qualified C++ baseline in any pool. Exact output and tail checks passed. The separate formal full-memory coverage criterion remains incomplete. Across **3,517/3,517** valid one-second NVML samples, median utilization was **99%**, median device memory use **73.43 GiB**, and median power **372.8 W**; these are sampled snapshots, not energy measurements. [Reconstruction report](results/packing-three-way/REPORT.md) · [Pool-level results](results/packing-three-way/primary.csv) · [All 108 periods](results/packing-three-way/periods.csv) · [Raw records, receipts and compiled artifacts](results/packing-three-way/timing/)

**New held-out 2048-row three-way comparison (Dec 3):** Completed **18/18 units and 108/108 periods** on six matched inputs and pools 1 / 64 / 1152. Exact outputs, tails, sentinels and headroom passed. Neither four-vs-two nor four-vs-C++ reached the preregistered 5% performance component in any pool; median four-vs-two throughput ratios were **+3.56/+3.56%, +4.13/+4.14%, +4.16/+4.17% wall/CUDA** (pools 1 / 64 / 1152). Full-memory coverage remains ineligible: only **29/108 period windows** satisfy the registered edge/gap rule, although all **3,312/3,312** individual sensor reads are valid. Median sampled utilization was **100%**, memory use **73.51 GiB**, and power **484.449 W**; peak sampled power was **517.997 W**. These are device snapshots, not energy measurements. [Reconstruction report](results/packing-three-way-2048/REPORT.md) · [Summary and pool decisions](results/packing-three-way-2048/summary.json) · [All 108 periods](results/packing-three-way-2048/periods.csv) · [3,312 NVML samples](results/packing-three-way-2048/nvml_samples.csv) · [Raw records and compiled artifacts](results/packing-three-way-2048/timing/)

**Earlier 512/2048-row paired comparison: four physical warps versus the qualified C++ baseline.** Completed **18/18 units and 144 periods** with the same 72 GiB full storage. Median paired wall-throughput changes for the four-warp implementation are **-1.12% / -1.39% / -1.42% at 512 rows** and **-0.14% / -0.95% / -1.07% at 2048 rows** (pools 1 / 64 / 1152; positive means four warps is faster).

The consistent 5% performance requirement passes in **0/6 groups**; the full requirement, including original memory telemetry, passes in **0/6 groups**. Every full-output, tail-preservation, source, graph, original-binary and headroom check passes. [Results and limits](results/packing-current-c-rows/OBSERVATIONS.md) · [Raw data and reconstruction](results/packing-current-c-rows/REPORT.md) · [Complete evidence ZIP](output/bundles/packing-current-c-rows-complete.zip)

![Paired 512/2048-row comparison against the qualified C++ baseline](results/packing-current-c-rows/figures/paired-row-size-ratios.png)

Fresh inputs 8401–8406 and pilot-frozen 384 / 78 R8 bursts keep row sizes paired within each unit. The measured CUDA-event sum is **74.468 minutes**. This is a synthetic reset-plus-normalization comparison on one H100. Earlier four-versus-two gains are selection evidence; they do not establish speedup over C++. The cohorts stay separate, with no pooled confidence interval, isolated hardware cause, energy or serving-default claim. The PDFs above retain their earlier scope. [Pause, stop and resume](analysis/packing-current-c-rows/SESSION.md)

**Latest paired packing study completed18/18 units and144periods.** With the same72GiB full storage, four-physical versus two-physical variants show median per-input wall-throughput gains of **5.06% / 5.40% / 5.79% at768rows**, versus **3.48% / 4.16% / 4.15% at2048rows** (pools1/64/1152). All full2048-row output/tail,original-binary,source/graph and headroom checks pass. The registered complete criterion is eligible in **0/6 size/pool groups**; performance components and full-memory telemetry remain separate. [Results and limits](results/packing-transition/OBSERVATIONS.md) · [Every period and raw reconstruction](results/packing-transition/REPORT.md) · [Complete portable ZIP](output/bundles/packing-transition-complete.zip)

![All paired768/2048packing conditions](results/packing-transition/figures/paired-row-size-ratios.png)

Fresh8301..8306inputs, fixed284/79R8bursts per768/2048period, and the same original implementations keep the two sizes paired inside each unit. Measured CUDA-event sum: **77.921minutes**. Different earlier512/1024cohort seeds and episodes stay separate in the [three-cohort descriptive comparison](results/packing-transition/across-cohorts/README.md). No pooled inference, universal dispatch boundary, isolated hardware cause, energy or serving-default claim. The PDFs above keep their earlier scope; this cohort is in the linked reports/ZIP. [Pause/stop/resume](analysis/packing-transition/SESSION.md)

**Latest query-policy study completed18/18 conditions and72periods.** Omitting live memory-information polling in an otherwise identical independent reader process passed **36/36 common utilization/power/temperature periods**. The complete narrower policy criterion **met** its all36-period,all18 paired-rate>=.99,exactness/headroom requirements. Memory bytes remain explicitly null; B does not satisfy the earlier full-memory criterion. [Final findings and tradeoff](results/memory-query-policy-v2/OBSERVATIONS.md) · [Every period and raw reconstruction](results/memory-query-policy-v2/REPORT.md) · [Complete portable ZIP](output/bundles/memory-query-policy-v2-complete.zip)

![Common versus full-memory coverage for all72periods](results/memory-query-policy-v2/figures/query-coverage-components.png)

Both profiles use the same original four-packing/reset,2048x4096 BF16,72GiB allocation and pilot-frozenR8 work. Device-memory observations come from full-query A; none are cached or zero-filled for B. This is a narrower information service, not full-telemetry repair, isolated API/GIL/driver cause, energy saving or engine-default recommendation. V1's local3-field schema failure and four closed unadmitted periods are preserved separately; V2 used new source/native qualification,pilot and fresh8201..8206 inputs. [Original failure](results/memory-query-policy/ADMISSION_FAILURE.md) · [Reproducible failure audit](analysis/memory-query-policy-v2/failure_audit.py) · [Resource/burst inventory](results/memory-query-policy-v2/diagnostic-audit/README.md)

**Sampler diagnostic completed18/18 conditions and72periods on identical GPU work.** An independent initialized process still left observation gaps: only **12/36 process periods** passed the original start/status/gap component, orderly lifecycle and separately added query-end guard. All18 pairs preserved at least99% of thread throughput on both clocks; all full-output, original-binary and headroom checks passed. The complete operational criterion remains unmet. [Final results and limits](results/process-sampler-diagnostic/OBSERVATIONS.md) · [Every raw period and file-only reconstruction](results/process-sampler-diagnostic/REPORT.md) · [Complete portable ZIP](output/bundles/process-sampler-diagnostic-complete.zip)

![Full sampler-method coverage components](results/process-sampler-diagnostic/figures/method-coverage-components.png)

Both arms use the same original four-packing/reset at2048x4096 BF16,72GiB allocation andR8/B79 work. Raw call/trace correspondence locates long host wrappers without identifying a pure API/GIL/driver cause. Parent CPU omits the independent reader; point resources are not whole-session averages or energy. One failed SSH was recovered from the already-closed original output without GPU replay. [Method/resource/burst inventory](results/process-sampler-diagnostic/diagnostic-audit/README.md) · [Call/trace context](results/process-sampler-diagnostic/call-context/README.md) · [Resume/stop controls](analysis/process-sampler-diagnostic/SESSION.md) · [Next separately registered query-policy study](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/118)

**1024/2048-row follow-up completed18/18 units and144periods.** Four packing's per-seed median wall-throughput advantage over two packing was **3.67% /2.25% /2.97% at1024rows**, versus **3.38% /4.18% /4.16% at2048rows** (pools1/64/1152). Every full-output/tail/source/binary check passed; no group met the consistent all-six/both-clock5% performance rule, and113/144periods had incomplete sensor coverage. No new operational preference is admitted. [Results and limits](results/packing-midpoint-continuation/OBSERVATIONS.md) · [Every period and raw record](results/packing-midpoint-continuation/REPORT.md) · [Complete portable evidence ZIP](output/bundles/packing-midpoint-continuation-complete.zip)

![Resumed cohort: all within-unit row-size interactions](results/packing-midpoint-continuation/figures/within-unit-row-size-interaction.png)

This matched cohort resumes11 complete December1 units with7 complete December2 units; six cancelled checkpoint periods remain separately retained and unadmitted. It records78.312 CUDA-event minutes,20,232R8 bursts and4,612 valid NVML points (100% point-median utilization,73.421GiB peak). These are measured-period observations, not whole-session averages, energy or independent cross-day replication. The10-page PDF above covers three earlier cohorts; these latest row-size results are in the linked reports/ZIP. [Pause/resume controls](analysis/packing-midpoint-continuation/SESSION.md)

**Paired512/2048-row packing study completed18/18 units and144periods at fixed72GiB allocation.** Four packing's per-seed median wall-throughput advantage over two packing was **14.97% /13.15% /12.10% at512rows**, versus **3.42% /4.26% /4.17% at2048rows** (pools1/64/1152). All full2048-row output/tail and original-binary checks passed.512rows meets the all-six/both-clock5% performance component, but incomplete sensor coverage prevents full operational adoption. [Results and limits](results/packing-row-factorial/OBSERVATIONS.md) · [Every period and raw record](results/packing-row-factorial/REPORT.md) · [Portable evidence ZIP](output/bundles/packing-row-factorial-complete.zip)

![All paired row-size packing conditions](results/packing-row-factorial/figures/paired-row-size-ratios.png)

This cohort records77.884 CUDA-event minutes,32,832R8 bursts and4,580NVML points (99% point-median utilization,73.421GiB peak).115/144periods had incomplete observation coverage. Rows change grid/reset/active bytes together; the comparison establishes no isolated hardware mechanism, energy saving or serving-engine result. The ten-page supplement above covers the three earlier completed cohorts; this new cohort is documented in the linked results and ZIP.

**Exact-input temporal repeat completed18/18 matched conditions and72 periods.** All input/reference/source/work/codegen checks matched the original; 18/18 conditions stayed within the chosen1% fractional change in B/A on both clocks. Maximum absolute changes were 0.820% (wall) and 0.811% (CUDA events). This is a same-day paired repeat on one H100, with the original5% criterion unchanged. [Paired comparison and every seed](results/packing-exact-repeat/paired-comparison/REPORT.md) · [Repeat raw evidence](results/packing-exact-repeat/REPORT.md) · [Portable original+repeat ZIP](output/bundles/packing-exact-repeat-reproduction.zip)

![Paired temporal changes for every condition](results/packing-exact-repeat/figures/paired-temporal-change.png)

The **same-run four-vs-two packing comparison completed18/18 units and72 periods** with72GiB allocated. Four packing was faster than two packing in every measured pair; median wall-throughput advantages at pools1/64/1152 were **3.25% /4.10% /3.91%**. No pool met the chosen consistent5% rule, so no new engineering preference is admitted. Both original binaries and all output checks passed. [Every paired seed and original records](results/four-two-packing-pipeline/REPORT.md) · [Sensor-quality audit](results/four-two-packing-pipeline/telemetry-audit/AUDIT.md) · [Static compiled evidence](results/four-two-packing-pipeline/static-artifacts/README.md)

![Every paired seed in the direct packing comparison](results/four-two-packing-pipeline/figures/four-two-packing-pipeline-gains.png)

This direct synthetic comparison collected37.98 CUDA-event minutes and2,227 valid NVML points (100% point-median utilization,73.38GiB peak);57periods had incomplete sampling coverage. Packing changes mapping, per-thread work and register allocation together, so these observations do not isolate a warp-count or register-pressure cause. A separately registered [exact-input remeasurement](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/108) retains the original source/seeds/orders/work and checks input/reference hashes before comparing clocks.


The **four-physical-warp candidate completed all 18 current-C comparison units and 72 measured periods**, with 72 GiB allocated across both implementations. Across six matched seeds, median wall-throughput changes at active pool sizes 1/64/1152 were **+0.03% / −1.02% / −1.08%**. Every output check passed, but no pool met the chosen +5% gain criterion: retain the unchanged C baseline for this tested workload. [Every seed, original records and portable verifier](results/four-physical-c-buffer-pipeline/REPORT.md) · [Resource and sensor-quality audit](results/four-physical-c-buffer-pipeline/telemetry-audit/AUDIT.md) · [Internal review and reproduction](results/four-physical-c-buffer-pipeline/FINAL_REVIEW.json)

![Every held-out seed in the four-physical candidate comparison with current C](results/four-physical-c-buffer-pipeline/figures/four-physical-c-buffer-pipeline-gains.png)

This synthetic repeated-source **reset plus normalization** study collected 36.63 CUDA-event minutes in the pinned Torch2.14.0+cu126 / CUDA12.9 compiler lane. Its 2,152 NVML observations had 100% median utilization and 73.38 GiB peak memory. Polling gaps and query overruns are retained; power samples do not establish energy savings. This is not isolated RMSNorm latency or default-engine serving speed.

The native energy pilot supported the counter, but process-attribution and sampler gates stopped the follow-ups before a complete energy comparison. Energy savings remain unevaluated. Every rejection and partial execution is preserved in the [energy-attribution evidence map](docs/energy-attribution-evidence.md).

The **two-physical-warp candidate also completed all18 current-C comparison units and72 periods**. Median wall-throughput changes at active pools1/64/1152 were **−2.56% / −4.96% / −4.96%**; all output checks passed and the unchanged C baseline is retained. The study collected37.30 CUDA-event minutes and2,190 valid NVML points (100% median utilization,73.38GiB peak), while58 periods had incomplete sampling coverage. One failed SSH was recovered from the already-closed original unit without rerunning GPU work; original failure bytes and the later download are retained. [Every seed and offline verification](results/two-physical-c-buffer-pipeline/REPORT.md) · [Full figure](results/two-physical-c-buffer-pipeline/figures/two-physical-c-buffer-pipeline-gains.png) · [Sensor audit](results/two-physical-c-buffer-pipeline/telemetry-audit/AUDIT.md) · [Transport recovery](results/two-physical-c-buffer-pipeline/TRANSPORT_RECOVERY.md)

Its preceding16-unit exactness qualification retained128 first comparisons and128 rechecks, with actual2-warps/96-registers/0-spills compilation. [Qualification](results/current-two-physical-qualification/REPORT.md) · [Portable exactness audit (ZIP)](output/bundles/two-physical-exactness-reproduction.zip). A separately registered [same-run four-vs-two packing study](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/106) now tests both candidates in each unit; comparisons across the earlier separate C campaigns do not establish a causal warp-count effect.

Before timing, the candidate passed **all 16 exact-output qualification units**, including matched and fresh seeds. Both outputs were bit-exact across 128 first comparisons and 128 same-input rechecks. Actual compilation reports 4 warps, 56 registers and 0 spills. [Qualification and matched-source audit](results/current-four-physical-qualification/REPORT.md) · [Registered performance question](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/92)

The earlier **eight-warp current-C comparison** completed 18/18 units and 72 measured periods with 72 GiB allocated. At active pool sizes 1/64/1152, its median wall-throughput changes were **−2.96% / −1.89% / −2.05%** across six matched seeds per pool. All output checks passed; no pool met the chosen +5% gain criterion. Separate studies use different seeds and do not establish the causal effect of warp count. [Earlier final report and every seed](results/current-c-buffer-pipeline/REPORT.md) · [Earlier sensor-quality audit](results/current-c-buffer-pipeline/telemetry-audit/AUDIT.md)

![Every held-out seed and pool in the current-C reset-plus-normalization comparison](results/current-c-buffer-pipeline/figures/current-c-buffer-pipeline-gains.png)

The earlier eight-warp study collected 36.92 CUDA-event minutes and 2,162 NVML observations, with 100% median utilization and 73.38 GiB peak memory. The linked 26-page PDF is the November 29 cumulative snapshot; newer results are linked here.

The separate single-final-round eight-warp candidate passed **all16 current-C exactness units**, including two fresh seed values. Both normalized output and updated residual matched bit-for-bit. All64 repeated-input hashes and 128 C-reference output hash pairs matched the preceding negative study, supporting the paired comparison. That exactness study collected no timing; the separately registered composite comparison is reported above. [Matched and fresh results](results/current-vllm-rounding-ablation/REPORT.md) · [Before/after exactness figure](results/current-vllm-rounding-ablation/figures/rounding-ablation.png)

We benchmarked fused and separate residual addition and RMSNorm between two BF16 matrix multiplications on one NVIDIA H100 80GB HBM3 using synthetic inputs. At 512 input rows, fusion improved throughput more at output width 4,096 than at 12,288 in **all 10 matched seeds**. The median difference in fusion gain was **0.866 percentage points**. [Matched-width results](results/vram-scaling/REPORT.md#continuation-of-the-earlier-comparison)

On November 29, five seeds completed all six batch-size and width combinations. The table gives the median change in fused throughput from each seed’s own 512-row baseline.

| Output width | Fused rows/s vs. 512 rows | Peak device memory |
| ---: | ---: | ---: |
| 4,096 | **+11.24%** at 3,328 rows | 71.48 GiB (89.74%) |
| 12,288 | **+9.90%** at 2,048 rows | 67.66 GiB (84.95%) |

At the larger batch, fusion beat the separate implementation in 5/5 matched seeds at width 4,096 and 3/5 at width 12,288. Larger batches also change matrix dimensions. Device memory includes four reference outputs retained for correctness checks. [Batch-size measurements](results/vram-scaling/REPORT.md#matched-change-at-high-versus-baseline-rows) · [Data review](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/70#pullrequestreview-6102928749)

On November 30, an exact next-day repeat completed all 30 original shape/seed pairs. Several larger shapes showed substantial changes in wall-throughput gain across dates and backend orders. The follow-up retains every pair and includes a post-hoc comparison of wall and coordinated CUDA-event timing. [Next-day results, raw records and offline verification](results/cross-day-repeat/REPORT.md)

The first host-stage collection completed five timing runs, including three instrumented runs with 172 measured burst calls. Its continuation completed the remaining three runs, so all eight registered conditions are available. The wider shape's mode comparison spans the two sessions and retains the time gap. Large wall/event differences occurred inside synchronization calls in the 1,536 × 4,096 observations, while their cause remains unresolved. [First collection](results/timing-diagnostic/REPORT.md) · [Continuation and all eight conditions](results/timing-continuation/REPORT.md)

Five fresh matched seeds then compared default spin and blocking end-event waits at feature/output width 4,096. Blocking reduced instrumented-burst main-thread CPU seconds per normalized row by **99.45–99.46% at 1,536 rows** and **24.84% at 3,328 rows**, using each backend's median across seeds. Every seed/backend comparison retained at least 99% of the spin arm's coordinated CUDA-event throughput. Only the smaller shape passed the chosen 50% CPU-reduction screen. All 20 timing units and four fresh qualifications passed their numerical gates. [Paired results, both backend orders and source/recovery lineage](results/event-wait-policy/REPORT.md) · [All five seeds in a figure](results/event-wait-policy/figures/event-wait-policy-ratios.png) · [Figure caption and source hashes](results/event-wait-policy/figures/event-wait-policy-ratios.json)

With blocking waits held fixed, three fresh seeds compared replay groups of 1, 8 and 32. At 3,328 rows, R8 reduced captured-burst CPU seconds per row by **97.78–97.92%** against R32, using each backend's median. Every seed/backend comparison retained at least 99% of both wall and CUDA-event throughput. R1 also passed at this shape. Both smaller-group candidates missed the CPU screen at 1,536 rows, and R1 fused wall throughput also missed its floor. These CPU clocks exclude between-burst bookkeeping. [Complete replay results and every criterion](results/replay-strategy/REPORT.md) · [All three seeds and three metrics](results/replay-strategy/figures/replay-strategy-ratios.png) · [Figure source hashes and caption](results/replay-strategy/figures/replay-strategy-ratios.json)

Four fresh matched seeds confirmed R8/blocking against R32/spin at 3,328 × 4,096 using the native burst path. Whole-window calling-thread CPU per normalized row fell by **98.21–98.28%**, using each backend's median across seeds. Every seed/backend retained at least 99% of both wall and coordinated CUDA-event throughput, passing all eight registered comparisons. This CPU scope includes the native collector loop and excludes setup and outer diagnostic work. All 16 timings and four qualifications are complete. [Final outcomes and raw evidence](results/wait-replay-factorial/REPORT.md) · [Every arm, seed and metric](results/wait-replay-factorial/figures/wait-replay-factorial.png) · [Figure source hashes and caption](results/wait-replay-factorial/figures/wait-replay-factorial.json)

[Host-timing evidence map](docs/host-timing-evidence-map.md) separates physical executions, reused qualifications, overlapping inputs and registered versus post-hoc comparisons. [Native-window protocol](experiments/wait-replay-factorial/PLAN.md) · [Review PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/83)

[Version-matched timing-method sources](docs/host-timing-method-sources.md) and a [reproducible post-hoc stage analysis](docs/replay-stage-context.md) document the API, clock and CPU-scope limits separately from the prospective outcomes.

The archived **7.43–7.58% operator latency reduction** compares against vLLM **0.10.0** at 1,024 × 4,096. A separately source-built vLLM **0.34.0** C-operator comparison completed all eight exact-output units in the custom Torch2.14.0+cu126 / CUDA12.9 compiler lane. The unchanged candidate failed all eight units: first-pass normalized outputs contained **40,228,532 bitwise element mismatches**, while updated residuals matched exactly. Both passes reproduced identical output hashes. That failed exactness experiment collected no timing. The separate final-rounding ablation above tests the changed BF16 rounding boundary under its registered matrix. [Complete negative result and reproducible audit](results/current-vllm-qualification/REPORT.md) · [Every fixture and both outputs](results/current-vllm-qualification/figures/current-c-exactness.png) · [Build, source and preserved failures](results/current-vllm-qualification/STATUS.md) · [C-operator versus compiled-engine scope](docs/current-vllm-dispatch-scope.md)

</details>

## Findings

The initial experiment compared a single-row Triton RMSNorm kernel using four or eight warps with eager PyTorch and shape-specialized TorchInductor on the same inputs.

At hidden width 4096 and one token row, the eight-warp kernel took **1.82–1.83 µs** across two runs. Compiled PyTorch took **2.11–2.12 µs**, giving the Triton kernel about **14% lower latency**. At 1,024 rows and width 8192, compiled PyTorch led both custom kernels in both runs. The difference between four and eight warps changes sign as the number of rows grows.

![Speed relative to compiled PyTorch at four row counts and two hidden widths](results/warp-comparison.png)

Each cell below contains the first run's median GPU time in microseconds. Each timing sample averages 32 consecutive invocations in a CUDA graph. The raw files retain all 21 samples per implementation and shape.

| Token rows | Hidden width | PyTorch eager | PyTorch compiled | Triton 4 warps | Triton 8 warps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4096 | 16.19 | 2.11 | 1.88 | **1.82** |
| 16 | 4096 | 24.57 | 2.20 | 1.94 | **1.89** |
| 128 | 4096 | 27.45 | 2.44 | 2.11 | **2.07** |
| 1024 | 4096 | 71.85 | 5.00 | **4.92** | 5.20 |
| 1 | 8192 | 16.75 | 2.55 | 2.19 | **2.13** |
| 16 | 8192 | 19.13 | 2.68 | 2.28 | **2.26** |
| 128 | 8192 | 26.58 | 3.04 | 2.60 | **2.58** |
| 1024 | 8192 | 144.21 | **8.36** | 8.49 | 8.96 |

[First run](results/h100.json) · [Repeat run](results/h100-repeat.json) · [Numerical checks](results/correctness.json)

## Reproduce on a GPU

The recorded runs used Linux, an H100 80GB HBM3, Python 3.12.16, PyTorch 2.7.1+cu128, Triton 3.3.1 and NVIDIA driver 550.144.03. A C compiler and a linkable CUDA driver library are required to build the Triton launchers. The compiled PyTorch baseline can also use a C++ toolchain.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
python check.py
BENCH_REVISION=$(git rev-parse HEAD) python benchmark.py --compiled --output run.json
```

For a single shape, add `--rows 1 --widths 4096`. To regenerate the figure, install Matplotlib in a local plotting environment and run `python plot_results.py`.

## Kernel and measurement

- The baseline Triton program loads one contiguous row and the shared per-column weight. It accumulates the sum of squares in FP32, applies reciprocal RMS with epsilon 1e-6, multiplies by the weight and stores BF16 output. Masked loads support widths up to 16384. [Kernel](kernels.py)
- The initial eight numerical scenarios cover random signed weights, zero rows, tiny and large inputs, and widths on either side of a power of two. Both warp counts passed against an FP32 reference with relative tolerance 0.005 and absolute tolerance 0.000001. Each timed backend also passed a reference check at each measured shape. [Numerical harness](check.py)
- All implementations use the same seeded synthetic inputs and return a new output. Validation, JIT compilation and graph capture finish before timing. Each round shuffles backend order. CUDA events bracket the replay, and the raw JSON records the median, quartiles and per-round averages. [Benchmark harness](benchmark.py)
- Inputs reuse the same addresses without an explicit cache flush. GPU clocks were unmanaged. These measurements cover this operator and graph-replay workload. Model serving latency, cold-cache performance and FlashInfer performance remain open questions.

## Fused residual addition and RMSNorm

The next experiment fused two operations at width 4,096. At 1,024 rows, three H100 seeds measured 10.068–10.113 µs for Triton and 115.666–115.844 µs for eager PyTorch. A regression discovered in review showed that intermediate BF16 rounding matters. All four compiled comparators missed that strict numerical contract in every checkpoint. [Kernel report](experiments/rmsnorm-residual/REPORT.md) · [Code review](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/8)

The in-place follow-up matched the released vLLM 0.10.0 CUDA operator at width 4,096. At 1,024 rows, the ordered warp-shuffle implementation lowered latency by 7.43–7.58% over three independent seeds with matching output bits. [Operator comparison, raw evidence and chart](experiments/rmsnorm-residual/vllm/SHUFFLE_REPORT.md)

The same kernel matched output bits at 256, 512 and 2,048 rows. Latency fell by 12.02–12.18% at 256 rows, 10.38–10.51% at 512 rows and 4.892–4.997% at 2,048 rows. The 128-row capture checks found differences in all three timing seeds and excluded those seeds before timing. [Row-count results, GPU samples and follow-up](experiments/rmsnorm-residual/vllm/TRANSFER_REPORT.md)

At 128 rows, reducing the two groups per lane independently resolved all 238 recorded bit differences. The new kernel matched the vLLM outputs in all seven checkpoints. Its latency improvement of 1.044–1.147% fell below the 5% threshold. [128-row report and replay evidence](experiments/rmsnorm-residual/vllm/SMALL_ROWS_REPORT.md)

A 16-warp implementation then kept the same ordered FP32 sum and matched vLLM bitwise in every checked case. At 128 rows, the three median latencies were 3.364–3.370 µs, about 15.8–16.0% lower than vLLM and 15.0–15.2% lower than the eight-warp kernel. [Three-way results, compiler evidence and chart](experiments/rmsnorm-residual/vllm/SMALL_ROWS_16W_REPORT.md)

In a sustained 8-stream workload with input restoration, the 16-warp kernel processed 41.254–41.526 million normalized rows per second. It led vLLM by 6.718–7.405% across three seeds and stayed within 0.6% of the 8-warp kernel. The in-window GPU activity medians were 100% in all nine backend-seed groups, with seven groups meeting the sample coverage requirement. [Sustained throughput and NVML record](experiments/rmsnorm-residual/vllm/SUSTAINED_128_REPORT.md)

The staged follow-up measured restoration and the operator separately with coordinated events on eight streams. The 16-warp operator stage was 14.975–15.107% faster than vLLM and within 0.11% of 8 warps in every seed. Restoration took about 52% of the Triton CUDA interval. [Stage timings and follow-up](experiments/rmsnorm-residual/vllm/COPY_SPLIT_REPORT.md)

For the immutable-input workload, a direct-output kernel matched both outputs bitwise while preserving the original activation and residual. It processed 85.572–86.463 million normalized rows per second over three seeds, 2.059–2.080 times the fastest input-preserving in-place baseline. [Throughput, power and raw evidence](experiments/rmsnorm-residual/vllm/SUSTAINED_OUT_OF_PLACE_REPORT.md)

With restoration copies absent from both graphs, the fused direct-output kernel delivered 15.12–21.43% more throughput than a vectorized BF16 addition followed by the matched 16-warp RMSNorm. Both paths preserved their input buffers and passed the bitwise output checks in all four seeds. [Comparison, H100 use and raw records](experiments/rmsnorm-residual/vllm/COPY_FREE_FUSION_REPORT.md)

At 255 rows, the same binaries passed every bitwise check and the fused kernel gave 12.77–14.03% more throughput than the copy-free two-kernel baseline across three independent timing seeds. [255-row results, chart and raw records](experiments/rmsnorm-residual/vllm/COPY_FREE_ROWS_255_REPORT.md)

At 256 rows, the prior 16-warp kernel disagreed with vLLM on 1,161 captured activations. An eight-warp implementation matched the new FP32 reduction order and both output bits. Fusion gave 12.38–12.48% more throughput than the matched copy-free two-kernel graph over three timing seeds. [Dispatch-boundary results, chart and diagnostic](experiments/rmsnorm-residual/vllm/COPY_FREE_ROWS_256_REPORT.md)

At 512 rows, the same three Triton binaries matched both BF16 outputs. Fusion processed 91.534–91.550 million rows per second and led the copy-free two-kernel graph by 19.74–19.76% across three independent timing seeds. [512-row throughput, power and raw records](experiments/rmsnorm-residual/vllm/COPY_FREE_ROWS_512_REPORT.md)

At 512 rows, the adjacent split schedule led the all-adds-first schedule by 3.18–3.26% with identical binaries and exact outputs. The registered effect required 5%. The Nsight qualification also recorded the server's hardware-counter permission result. [Scheduling and throughput](experiments/rmsnorm-residual/vllm/SPLIT_SCHEDULE_512_REPORT.md) · [Counter qualification](experiments/rmsnorm-residual/vllm/COPY_FREE_MEMORY_512_QUALIFICATION.md)

At 512 rows, a separate tuning seed selected an 8,192-element addition tile. It led the original split path by 0.438–0.453% over three independent seeds, below the 5% threshold. Fusion led the tuned split by 19.206–19.230% with both BF16 outputs matching exactly. [Tile selection, independent results and H100 observations](experiments/rmsnorm-residual/vllm/SPLIT_ADD_TILES_512_REPORT.md)

Between two BF16 projections at 512 × 4,096, fusion led the tuned split by 1.256–1.359% in all three independent seeds. Both projection results and both residual/RMSNorm outputs matched bitwise. [Full-chain results, chart and resource observations](experiments/rmsnorm-residual/vllm/PROJECTION_CHAIN_512_REPORT.md)

At 12,288 downstream columns, the same residual kernels matched all four outputs and fusion improved chain throughput by 0.362–0.536% across three independent seeds, below the 1% threshold. [Wide-projection results and H100 observations](experiments/rmsnorm-residual/vllm/PROJECTION_TAIL_12288_REPORT.md)

At the intermediate 6,144-column width, fusion led by 0.911–1.034%. One of three exact independent seeds cleared 1%. [Three-width comparison and raw results](experiments/rmsnorm-residual/vllm/PROJECTION_TAIL_6144_REPORT.md)

The five-hour study repeated nine original projection comparisons and added 57 matched-seed width measurements. Its first nine complete seeds gave a median width contrast of +0.871 percentage points. The two-hour follow-up completed the tenth seed and recorded 32 batch-size timing cases, including two cells beyond the five complete seeds. [Five-hour study](results/projection-paired/SESSION.md) · [Comparison dataset and device samples](results/projection-paired/session-data.zip) · [Two-hour study](results/vram-scaling/REPORT.md)

Mapping eight logical warp groups onto four physical warps preserved both BF16 outputs at 512 × 4,096. Throughput was 0.032–0.090% lower and observed power medians were 10.07–11.56 W lower across three independent seeds. [Kernel, compiler evidence and H100 results](experiments/rmsnorm-residual/vllm/FOUR_PHYSICAL_WARPS_512_REPORT.md)

With equal work per period, the same four-warp binary used 0.844–2.183% less energy per row in the gross NVML windows. Two of three independent seeds reached 1.5%, and query padding reached 2.274 seconds. [Energy results, boundary sensitivity and raw data](experiments/rmsnorm-residual/vllm/FOUR_WARP_ENERGY_512_REPORT.md)

With a 50 ms combined counter boundary limit, two complete independent seeds showed 2.237–2.244% less energy per row. A third seed yielded only one eligible pair after the registered repeat. [Short-boundary results and NVML delay evidence](experiments/rmsnorm-residual/vllm/ENERGY_COUNTER_BOUNDARIES_512_REPORT.md)

Using the timestamps attached to NVML field readings recovered three periods with slow opening calls. Two complete seeds showed 1.360–1.779% less energy per row, and one reached the 1.5% threshold. The third seed supplied one eligible pair after two slow closing calls. [Field timestamps, raw results and resource observations](experiments/rmsnorm-residual/vllm/TIMESTAMPED_NVML_ENERGY_512_REPORT.md)

With eight times the fixed work per period, all three exact timing seeds completed both backend orders. Gross energy savings were 1.180–1.599%, with throughput 0.045–0.057% lower. The sensitivity lower bound at 1,000 W cleared 1.5% in one seed. [Long-window evidence, chart and recovery record](experiments/rmsnorm-residual/vllm/LONG_WINDOW_ENERGY_512_REPORT.md)

## Sustained H100 compute

In 20 runs of a BF16 prefill projection, the H100 completed 1.50 million matrix products over 902.18 measured seconds. The 16,384-row shape reached a median of 682.19 TFLOP/s. Gaps in device sampling limited confirmation of sustained activity to eight runs. [Full results, throughput and resource charts](experiments/prefill-gemm/REPORT.md) · [Workload and protocol](experiments/prefill-gemm/README.md) · [Tracking issue](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/3)

Direct NVML met the activity-sample coverage criterion in all six seeds. The CLI met it in three. The median NVML-to-CLI throughput ratio was 0.99873 on this H100 workload. [Observation methods, raw samples and comparison](experiments/observer/REPORT.md)

## Row tiling and the continuing experiment

Grouping two or four token rows per program passed all 60 numerical checks. At the 1024×8192 target, the fastest grouped variant took 8.63 and 8.59 µs across two runs. The best one-row variant took 8.46 and 8.39 µs. The default remains one row. [Row-tiling report](results/row-tiles/REPORT.md)

The five-width follow-up found one qualifying shape. At 1024×4104 the two-row, four-warp kernel reduced latency by 5.42–5.77% against the best one-row configuration in two independent processes. [Width-sweep results and reproduction](results/width-sweep/REPORT.md) · [Experiment PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/2)

The fresh three-seed neighborhood check retained the 4104 recommendation: its two-row, four-warp candidate beat the fastest one-row Triton variant by 5.33–5.56% and compiled PyTorch by 10.46–10.72%. Widths 4103 and 4105 also passed in all three seeds, while 4112 missed the one-row threshold in two seeds. [Report and evidence](results/width-neighborhood/REPORT.md) · [PR #61](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/61).

At 32,768 rows, the two-row/four-warp candidate did not reach the preregistered 5% gain over the fastest one-row Triton kernel in any of four widths across three seeds. Widths 4103 and 4105 gained about 3.0% and 1.9%, while 4104 and 4112 were about 1.2% slower. All 12 checkpoints passed both numerical gates and memory guards. The runner recorded 76,992 kernel invocations and 16.67 seconds of CUDA event intervals. Sparse one-second telemetry observed peaks of 99% GPU busy, 100% memory busy, 4,800 MiB VRAM and 583.19 W, but median GPU and memory busy were both 0%, so it does not establish sustained saturation. [Throughput-scale report and raw H100 records](results/throughput-neighborhood/REPORT.md) · [PR #63](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/63).

At 32,768 rows, the four-row/four-warp candidate beat the fastest one-row Triton kernel by 11.84–13.14% at widths 4,103 and 4,105 and cleared the 5% margin over compiled PyTorch in all three seeds. At widths 4,104 and 4,112 it averaged about 1.1% below the fastest one-row kernel. [Full checkpoint and telemetry audit](results/sustained-throughput/PROGRESS.md) · [PR #65](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/65).

The follow-up completed all 24 registered cases across eight nearby widths and seeds 53–55. At 32,768 rows, the four-row kernel beat both references by at least 5% in every seed at widths 4,107, 4,109, 4,111 and 4,113. [Registered scope and criteria](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/66) · [Eight-width measurements](results/width-dispatch/PROGRESS.md)

```bash
python3 lab.py init --plan plans/width-sweep.json
python3 lab.py step
python3 lab.py status
```

[PyTorch RMSNorm](https://docs.pytorch.org/docs/2.7/generated/torch.nn.RMSNorm.html) · [Triton reduction tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) · [FlashInfer RMSNorm](https://docs.flashinfer.ai/generated/flashinfer.norm.rmsnorm.html)

## Recheck measurements with their original runner

Four studies recorded the exact version of a shared kernel or experiment runner. From a full clone, run their original auditors with the following command. It compares the published datasets with the current checkout, opens a temporary local clone at the measured revisions, and prints the verified checkpoint and interval counts. It uses Git and Python on CPU.

```bash
python3 scripts/verify_frozen_results.py
```

[1,024-row width neighborhood](results/width-neighborhood/REPORT.md) · [32,768-row width neighborhood](results/throughput-neighborhood/REPORT.md) · [512-row load cache](experiments/rmsnorm-residual/vllm/input-load-cache-512-results/REPORT.md) · [24-case width dispatch](results/width-dispatch/PROGRESS.md)
