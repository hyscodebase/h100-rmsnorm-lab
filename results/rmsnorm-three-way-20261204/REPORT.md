# Native and routed fused residual RMSNorm in vLLM 0.34.0

A uses the original vLLM C provider. B routes the same C provider through the eligibility wrapper. C routes eligible calls to the Triton candidate. A fresh engine served each arm on one H100. Every accepted triple used the same model, 512 ordered Dolly prompts, fixed 48-token outputs and eight synchronized timed generations per arm. Each ratio is a within-input throughput change.

## Primary and time-limited cohorts

The registered primary cohort completed 48/48 triples for seeds 9600–9611. The extension uses later seeds. The primary endpoint is the B/A change. The table reports separate medians for each contrast. Extension denominators are schedule ceilings. Collection ended at the registered time limit.

| Cohort | Model | Mode | Complete / registered | B/A | C/B | C/A |
|---|---|---|---:|---:|---:|---:|
| Primary | qwen3 | eager | 12/12 | -3.14% | -3.48% | -6.50% |
| Primary | qwen3 | graph | 12/12 | -0.37% | +0.10% | +0.05% |
| Primary | mistral | eager | 12/12 | -3.15% | -2.32% | -5.68% |
| Primary | mistral | graph | 12/12 | +0.10% | +0.38% | +0.18% |
| Extension | qwen3 | eager | 6/48 | -2.73% | -3.26% | -5.42% |
| Extension | qwen3 | graph | 7/48 | +0.15% | -0.60% | +0.01% |
| Extension | mistral | eager | 7/48 | -2.83% | -3.25% | -5.41% |
| Extension | mistral | graph | 6/48 | +0.27% | +0.04% | +0.41% |
| All | qwen3 | eager | 18/60 | -3.14% | -3.27% | -6.37% |
| All | qwen3 | graph | 19/60 | -0.08% | -0.02% | +0.01% |
| All | mistral | eager | 19/60 | -3.08% | -2.70% | -5.46% |
| All | mistral | graph | 18/60 | +0.12% | +0.18% | +0.25% |

The paired Graph-minus-eager changes below use complete same-input pairs in the primary cohort. Intervals are pointwise order-statistic intervals for the median, conditional on independent draws from a common continuous distribution.

| Model | Contrast | Matched seeds | Median change [interval], pp | Positive |
|---|---|---:|---:|---:|
| qwen3 | stock / native | 12 | +2.60 [+0.96, +4.90] | 11 |
| qwen3 | candidate / stock | 12 | +3.81 [+1.64, +6.05] | 12 |
| qwen3 | candidate / native | 12 | +6.55 [+5.85, +8.69] | 12 |
| mistral | stock / native | 12 | +3.22 [+1.69, +3.95] | 11 |
| mistral | candidate / stock | 12 | +2.62 [+1.78, +4.05] | 12 |
| mistral | candidate / native | 12 | +5.72 [+4.53, +7.10] | 12 |

Across modes, matching complete output hashes occurred in 0/36 accepted same-input model–seed pairs. All three implementations agreed within each accepted triple. A single differing token changes the whole-batch digest.

## Observed throughput thresholds

| Primary cohort | Mode | Contrast | At least −1% | At least +1% |
|---|---|---|---:|---:|
| qwen3 | eager | stock / native | 0/12 | 0/12 |
| qwen3 | eager | candidate / stock | 0/12 | 0/12 |
| qwen3 | eager | candidate / native | 0/12 | 0/12 |
| qwen3 | graph | stock / native | 9/12 | 2/12 |
| qwen3 | graph | candidate / stock | 10/12 | 3/12 |
| qwen3 | graph | candidate / native | 10/12 | 3/12 |
| mistral | eager | stock / native | 0/12 | 0/12 |
| mistral | eager | candidate / stock | 1/12 | 0/12 |
| mistral | eager | candidate / native | 0/12 | 0/12 |
| mistral | graph | stock / native | 10/12 | 0/12 |
| mistral | graph | candidate / stock | 12/12 | 3/12 |
| mistral | graph | candidate / native | 12/12 | 1/12 |

## Coverage and shutdown

74 accepted triples contributed 1,776 timed generations and 43,646,976 output tokens. The terminal coordinator state was `deadline`. The 240 registered units comprise 74 measured, 165 not_started, 1 partial. The compact audit records missing seeds and partial units. Diagnostic workers outside the registered schedule are excluded.

1,062 observations inside timed intervals yielded sample-weighted means of 79.5% board utilization and 625.5 W power, with a peak sampled allocation of 63.16 GiB board memory.

The registered cutoff was 2026-12-04T15:00:00+00:00. The independent NVML check found zero compute processes on the assigned NVIDIA H100 80GB HBM3 at 2026-12-04T15:00:00.000143+00:00. Timing covers offline prefill and decode. Differences between routes also include their invocation paths, and these measurements cannot attribute time solely to host dispatch or establish request-level latency.

## Reproduction

[Compact audit](audit.json) · [Per-triple rates](triples.csv) · [Per-generation times](repeats.csv) · [Median contrasts and intervals](median_contrasts.csv) · [Order strata](order_sensitivity.csv) · [Repeat sensitivity](repeat_sensitivity.csv)

With Python 3.11 or later, run the exporter with `--from-package` pointing to this directory and `--output-dir` pointing to a new directory. This rebuilds the report and all tables from the compact audit and repeat ledger. The private raw evidence contains machine identifiers and paths. The original export audited that archive and verified its nested source against the registered checksums.

- Final raw archive SHA-256: `8064203908fdce94a361c12ecfefb664eacac885c01e2871627156cc8a8a84c4`
- Deployed source archive SHA-256: `c6e26b2b4c573e4230ddbe7a48695cfe5c436555c8c8a265fc942e4ddbbb3d21`
- Registered protocol SHA-256: `de6b99e9887a9853f69fd766879d03f7a9d4f811ce82800c42895705c154ff83`
- Registration SHA-256: `dc1e78a8adc4161c5cbdc3d75a4d7ba8c1d8fc1ac6c646bc9ea71e3da4e7aade`
- Repeat ledger SHA-256: `dabb025a390b6b2f715a8d8e46b46bd9e6f1112af2112d606513037acc70ae05`
