# Qwen3-8B transfer on one H100

The eight-warp Triton candidate preserved both BF16 residual RMSNorm outputs in every checked model call. It did not consistently improve offline Qwen3-8B output throughput over the shipped vLLM 0.10.0 fused kernel. At 256 simultaneous short requests, where the candidate also ran in decode, throughput decreased by **4.96–6.12%** across three inputs. The shipped kernel remains the choice for these configurations.

## Workload and comparison

The pinned [Qwen3-8B checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) ran on one NVIDIA H100 80GB in BF16 using the released vLLM 0.10.0 V0 eager engine with FlashAttention. Requests used reproducible synthetic token IDs, greedy generation and fixed output lengths. Both arms share the same engine, weights, settings, wrapper and guard costs. The comparison therefore describes offline generation on this version and stack. Engine first-token times do not include HTTP, a load generator or remote clients.

The stock arm always uses the shipped fused residual addition and RMSNorm. The candidate arm replaces it only at width 4,096 with 256–2,048 rows on aligned contiguous BF16 buffers. Both arms retain the shipped path on other shapes. The earlier 19.2% figure compares a different candidate with a tuned split path in an isolated operator graph. It is a separate comparison with a different baseline. [Earlier split comparison](../../experiments/rmsnorm-residual/vllm/SPLIT_ADD_TILES_512_REPORT.md)

## Primary timings

| Case | Requests × prompt tokens | Output tokens per request | Candidate calls per generation | Throughput change across 3 seeds | Median gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single short prefill | 1 × 512 | 32 | 72 | −0.70% to +0.58% | −0.24% |
| Batched short prefill | 4 × 128 | 32 | 72 | −5.40% to +1.77% | −0.03% |
| Long prefill | 1 × 2,048 | 32 | 72 | −0.19% to +0.17% | −0.04% |
| 16-request decode | 16 × 64 | 96 | 72 | −1.79% to +0.76% | −1.43% |
| 256-request decode stress case | 256 × 8 | 32 | 2,304 | −6.12% to −4.96% | −5.30% |

Generated token digests matched within every measured seed. In the 256-request case, 72 calls cover the 2,048 prefill rows and 2,232 calls cover 31 decode steps of 256 rows each. The stock median time to first token was 69.62–70.16 ms across seeds and the candidate was 69.57–70.08 ms. At 16 requests, decode remains on the shipped operation. These counts describe dispatch, without estimating each phase's GPU time.

The batched prefill seed 4603 includes 594 ms and 683 ms maxima in the stock and candidate blocks, respectively, compared with typical individual run times near 365–370 ms. Those runs remain in the primary estimates. As a descriptive sensitivity check, taking the median of individual runs in each arm yields changes from −0.34% to +2.29% for this case. Across the 256-request case it yields −5.96% to −5.22%, with the same direction as the registered metric.

## Which phase changes model throughput?

The three-arm experiment keeps the 256-request workload fixed within each of three fresh seeds. The prefill-only arm uses the candidate at exactly 72 calls with 2,048 rows and the stock operator at all 2,232 decode calls. The full candidate swaps those decode calls too. All three arms generate identical token IDs in every measured generation.

| Seed | Stock (output tok/s) | Prefill only (output tok/s) | Prefill and decode (output tok/s) | Prefill only vs stock | Added decode swap vs prefill only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4701 | 10,285 | 10,551 | 9,579 | +2.58% | −9.21% |
| 4702 | 10,135 | 10,083 | 9,918 | −0.52% | −1.64% |
| 4703 | 9,994 | 9,626 | 9,468 | −3.68% | −1.65% |

Adding the decode swap lowered measured throughput in every independent seed. The prefill-only comparison changed sign. The two stock periods in seed 4703 differed by about 10% and the decode penalty varies across seeds, so the experiment supports the observed direction more narrowly than any single effect estimate. The median engine first-token times were clustered near 70 ms, while the median end-to-end request times for the full candidate were 792–805 ms versus 746–752 ms for prefill only. The A/B/C comparison locates the change at decode dispatch in this configuration. It does not identify a hardware bottleneck.

## Coverage and device observations

All **6 qualification units and 18 timing units** produced accepted checkpoints. Shadow comparisons covered **19,584 eligible model calls** across the qualification and fresh-input gates, with zero bit mismatches in either tensor. There are **624 measured generations** and **2,131,968 generated tokens**, counted with repetition, in **415.962 seconds of timed generation**. These totals exclude model initialization, warm-up and shadow runs. The counts are not independent sample sizes.

The completed unit files contain **1,155** valid device samples including model setup and teardown. The largest observed memory reading was **53,072 MiB** and the largest observed board power reading was **467.99 W**. For timestamped high-batch runs, 182 point samples fell inside a timed generation window. Those sparse samples describe observed points. The campaign did not integrate energy or measure DRAM/L2 traffic. See the [device summary](device-summary.json) and [per-seed timing summary](summary.json).

## Reconstruct

From the repository root, run:

```sh
python3 -B experiments/qwen3-model-transfer/summarize.py results/qwen3-model-transfer/checkpoints
python3 -B experiments/qwen3-model-transfer/summarize_device.py results/qwen3-model-transfer
```

The [protocol](../../experiments/qwen3-model-transfer/PLAN.md), [256-request protocol](../../experiments/qwen3-model-transfer/DECODE256.md), [phase protocol](../../experiments/qwen3-model-transfer/PHASE_ABLATION.md), [environment and source hashes](provenance.json), [setup attempts](ATTEMPTS.md), [checkpoints](checkpoints/) and [GPU samples](telemetry/) are retained. Weights remain available at the pinned model revision.
