# Qwen3-8B stock and candidate on vLLM 0.34.0

The GPU deadline is December 4, 2026, 11:59 KST (02:59 UTC). Finish or terminate GPU work before that boundary and keep receipts for partial attempts. Use only the previously assigned H100. The older-version campaigns yielded their coordinator locks and kept their own archives.

Use the official vLLM 0.34.0 CUDA wheel, PyTorch 2.14.0+cu130, the recorded process-local CUDA compatibility libraries, and the pinned Qwen3-8B revision. Use a single H100, BF16, greedy generation with fixed lengths, and identical model, input token IDs, scheduler limits, and Triton attention in both arms. Fix the IR priority to vLLM's shipped C provider followed by native fallback. Disable Inductor compilation in both modes to hold the kernel route fixed and isolate eager versus full decode CUDA Graph. This configuration represents an explicit vLLM execution setting. Factory-default compiled operation is outside the comparison.

Stock calls the shipped vLLM C CUDA residual RMSNorm. The candidate replaces that call only for aligned contiguous BF16 buffers at width 4,096 and the registered row count. It uses the late-rounding revision that was previously qualified against the current C operator. The earlier vLLM 0.10.0 candidate has a different rounding contract. Each new process checks the current candidate against the stock CUDA operator on eight independent fixture families before model timing. Eager validation checks both BF16 outputs using real model inputs off the timed path. Graph validation records the actual stock or candidate call inside capture and requires the registered full decode graph to replay for every expected decode step in each validation generation. Both modes check exact generated tokens and lengths during and after timing.

The first schedule runs the 256-request, 8-input-token, 32-output-token case in both modes per seed. Additional cases use longer generation and 320 requests. Stock and candidate run in independent engine processes, with AB and BA order alternating by seed. Each case uses the same input IDs in both arms and both modes. Model startup, warmup, and correctness checks are excluded from timing. The unit is one case and seed. Repeated generations within an arm are technical repeats.

For each mode, report candidate throughput divided by its corresponding stock throughput minus one. Closed stock and candidate runs must agree on the input and output digests within each mode. The original coordinator also required matching output digests across modes before calculating its paired difference. The checkpoint auditor additionally reports differences for identical inputs and fixed output lengths as a descriptive comparison, flags any cross-mode output divergence, and reports the identical-output subset separately. Use throughput as the primary measure and preserve sampled board metrics and latency fields where available. The dataset is an offline synthetic-token workload on one model and GPU.

Attempt a1 failed in FlashInfer's sampler JIT because the installed CUDA compiler and headers had different versions. Attempt a2 pins the supported vLLM native sampler in both arms and retains the failed attempt's logs. The reduced configuration holds the attention backend, compilation mode, and selected normalization provider constant across arms.

## Conditional larger-batch comparison

If the primary schedule finishes normally with time left, run the same stock/candidate by eager/Graph design at 384 and 512 simultaneous requests, each with 8 input tokens and 48 output tokens. Use new seeds beginning at 7300 and preserve the original deadline. This extends coverage above the primary 320-request workload and reuses shapes from the historical workload grid. The second schedule keeps separate registration and receipts. It acquires the primary lock, checks that the original H100 is idle, and exits without GPU work if the primary evaluation was paused, failed, or timed out.

## December 4 extension to 15:00 KST

Preserve the 11:59 KST stage and its own archive. After that timestamp, acquire its coordinator lock and check the same bound H100 is idle. Verify its measured receipts and archive before the handoff. Resume in its frozen order, skipping each fully measured pair. An interrupted pair starts both arms from the beginning and leaves the original attempt in its archive. If the previous stage was paused or failed, close the extension without invoking the GPU.

After the remaining 8-token inputs, compare 64-input-token workloads at the same 384 and 512 request counts and 48 generated tokens. Use seeds starting at 8100 with the same worker and both execution modes. The 64-token inputs expand the prefill token budget while preserving the decode batch sizes. Report these conditions by workload and apply the same correctness checks. The extended GPU cutoff is December 4, 2026, 15:00 KST (06:00 UTC).

## Held-out natural text and second model through 16:26 KST

Preserve the 15:00 checkpoint and archive. The held-out window begins after the previous lock is released and the same assigned H100 is idle. It uses fresh seeds starting at 9100 and a separate archive. It ends December 4, 2026 at 16:26 KST (07:26 UTC).

Use the original Qwen3-8B model revision and the official Mistral-7B-Instruct-v0.3 revision `c170c708c41dac9275d15a8fff4eca08d52bab71`. Both have BF16 residual RMSNorm with hidden width 4,096. Mistral uses the same candidate arithmetic specialized to its model epsilon `1e-5`; Qwen3 retains `1e-6`. Each model uses its own stock provider and passes the eight-fixture numerical gate, eager model-input checks, and the registered CUDA Graph replay checks independently. Use the same vLLM 0.34.0, compiler setting, attention backend, and sampler as before.

Choose the same seeded Dolly rows in each model, concatenate each instruction and any context, and cut the shared text to its first 160 Unicode characters before model-specific tokenization. Keep text and row-selection digests as well as the actual token IDs digest and token lengths for each model. Each arm and execution mode receives identical model-specific input IDs. Require exact generated tokens between stock and candidate within each model and mode. Start with six seeded blocks of 384 concurrent requests and 48 output tokens. The schedule then also includes 512 requests. Model order, execution-mode order, and arm order alternate with the seed. If a numerical or dispatch gate fails, report the failure and preserve available evidence separately; the other registered model and workload can continue.

## Independent 512-request repeat through 17:56 KST

Close and preserve the 16:26 archive before starting a separate run on the same H100. Focus on 512 concurrent requests and 48 generated tokens for both Qwen3 and Mistral. Use new Dolly row selections starting at seed 9400. Keep the same source bytes for the transfer worker, the model-specific candidates, and the input corpus. Complete two model arms by two runtime modes for each input seed and preserve all available receipts at 17:56 KST (08:56 UTC). The run tests the workload where the two models showed different directions in the first few matched samples.

The first two handoff attempts timed out while querying GPU process state with `nvidia-smi`. Both collected zero timing results. Their records remain in the failed attempt directory. The successful retry verified the same H100 UUID and idle status through NVML and started at 16:29:41 KST. The transfer worker, models, seed order, and 17:56 cutoff stayed fixed.

## Continue the registered 512-request sequence through 18:30 KST

After the 17:56 KST archive closes, bind to its registration and the same H100. Audit all earlier receipts, then run its remaining case and seed pairs in the original order. Repeat both arms of any interrupted pair. Mark eager and Graph comparisons that straddle the handoff and retain them alongside same-window results. The extended cutoff is December 4, 2026 at 18:30 KST (09:30 UTC).

## Carry completed pairs across both windows through 20:00 KST

The next continuation uses the same ordered 512-request registration. With `--resume-registered`, pass the latest run to `--after-previous-window` and every earlier run in the same sequence to `--completed-window`, oldest first. The coordinator requires the complete chain, verifies each registration and archive digest against the previous handoff, and reads completed pairs and rejected workloads from the verified archives. Each case, seed and mode can contribute one measured receipt across the sequence. Only unfinished pairs enter the final window, which closes December 4, 2026 at 20:00 KST (11:00 UTC).
