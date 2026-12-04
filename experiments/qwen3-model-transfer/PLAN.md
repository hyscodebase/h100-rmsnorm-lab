# Does a Qwen3-8B generation run benefit from an alternate residual RMSNorm kernel?

Freeze Qwen3-8B at `b968826d9c46dd6066d109eabc6255188de91218` and the released vLLM 0.10.0 wheel. Use one H100, BF16 weights and activations, vLLM V0 eager execution, greedy fixed-length generation, no request detokenization and no prefix caching. The model sees reproducible synthetic token IDs. This is offline model generation, with engine request timing when available, and does not evaluate an HTTP service or task quality. It also does not represent the latest default vLLM configuration.

Both arms use the same wrapper and the same model weights and engine settings. Stock always invokes the shipped residual RMSNorm. The candidate replaces that operation only for contiguous, distinct and aligned CUDA BF16 buffers at width 4,096, epsilon 1e-6, and 256–2,048 rows. It reuses the existing eight-warp, two-rounding in-place path. All other operations retain the shipped path.

| Case | Prompts | Tokens per prompt | Generated tokens per request |
| --- | ---: | ---: | ---: |
| prefill512 | 1 | 512 | 32 |
| batch512 | 4 | 128 | 32 |
| prefill2048 | 1 | 2,048 | 32 |
| decode | 16 | 64 | 96 |

Seed 4600 qualifies each case. The shadow pass checks both tensors bit for bit at every eligible call on the stock path. The standalone candidate pass must invoke the candidate for the same count and return the same output token IDs. Zero eligible calls and any mismatch reject the timing case. The recorded qualification calls include internal engine timings and overhead; these do not constitute performance observations. Never time a rejected case.

For each eligible case, independently time seeds 4601–4603 using stock/candidate/candidate/stock or the reverse, with warm-up in both arms and a fresh shadow gate. Each period repeats generation eight times on the same inputs with prefix caching disabled. Save all runs, failures, input/output digests, candidate call counts and partial coverage. Compare period output tokens per wall second and summarize paired gains separately by case and seed. Small differences, inconsistent signs, or unmeasured cases provide no basis for recommending the candidate. With three seeds the ranges are descriptive. Matching token digests show identical output for these inputs.

Run one case and seed at a time under the shared H100 lock and copy each closed JSON before dispatching the next unit. The current session stops new work before 23:35 KST on December 3, 2026, with an outer per-unit timeout and a pause marker. Keep model weights and installation files in the remote experiment cache. Store sanitized, public result summaries and source in the repository.
