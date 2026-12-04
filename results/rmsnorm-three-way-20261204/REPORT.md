# Native and routed fused residual RMSNorm in vLLM 0.34.0

All 48 preregistered model × mode × seed comparisons have completed on the assigned H100. The three paths agreed on all timed output tokens in each comparison. The server continues into the time-limited extension. [Study protocol](../../experiments/qwen3-modern/THREE_WAY.md) · [Worker digests and observations](triples.csv)

| Model | Execution mode | Wrapped C versus original C | Triton versus original C |
|---|---|---:|---:|
| Qwen3-8B | eager | -3.14% [-4.08, -2.35] | -6.50% [-6.79, -5.05] |
| Qwen3-8B | graph | -0.37% [-2.64, +0.43] | +0.05% [-1.00, +2.88] |
| Mistral-7B | eager | -3.15% [-3.36, -2.41] | -5.68% [-6.33, -4.26] |
| Mistral-7B | graph | +0.10% [-0.94, +0.32] | +0.18% [-0.11, +0.77] |

Each entry is the median of 12 within-seed throughput changes, followed by the third and tenth ordered changes. These pointwise median intervals have 96.14% nominal coverage under independent continuous sampling.
