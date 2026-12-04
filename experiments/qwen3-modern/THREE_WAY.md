# Comparing unwrapped native, wrapped native and Triton in vLLM

Protocol registered for the evening of 2026-12-04 KST before collection of the three-arm cohort. The H100 allocation ends at 2026-12-04 15:00 UTC (2026-12-05 00:00 KST).

## Question and estimands

How much does the shared RMSNorm wrapper cost relative to the original vLLM provider? Does replacing the wrapped native implementation with the numerically qualified Triton candidate change throughput further? Does the sum of these changes persist under full decode graph replay?

For a given model, seed and mode, A is vLLM's original C provider with its original function installed. B passes through the eligibility wrapper and uses the same C provider. C uses the same wrapper and invokes Triton on eligible decode inputs. A retains the same engine configuration as B and C, including explicit provider priority. Its result concerns an unmodified RMSNorm provider in this configuration.

Measure each arm's full-batch generation throughput as total output tokens divided by total synchronized generation wall time. Report 100 × (B/A − 1) for the wrapper, 100 × (C/B − 1) for replacement within the wrapper, and 100 × (C/A − 1) for the overall substitution. Here letters denote throughputs. These ratios compose multiplicatively. For inputs measured under both modes, subtract each eager percentage change from the corresponding Graph change before computing the median across seeds.

## Inputs and controls

Use one assigned NVIDIA H100 80 GB and official vLLM 0.34.0. Qwen3-8B and Mistral-7B-Instruct-v0.3 use their prior pinned weights, tokenizers and respective normalization epsilons. Select 512 Dolly prompts per seed, retain the first 160 characters, fix output at 48 tokens with greedy sampling and ignore EOS. Both models receive the same source texts. Preserve the historical BF16, Triton attention, sampler and compilation NONE settings. Compare eager to FULL_DECODE_ONLY at the registered batch size.

Launch a fresh engine for each arm and use eight timed generations. Keep input and full ordered output hashes per same-mode triple, provider/capture/replay evidence, process exit status, source fingerprints and GPU telemetry. Use numerical and replay checks outside the timed generation loop. A full ordered output hash can differ across execution modes. The largest experimental unit for inferential summaries is the input seed. Batch repetitions in one engine are technical repeats.

## Collection and stopping

The first diagnostic seed is 9599 and uses the previously frozen wrapped-native worker to check the cached runtime. It is excluded from the study. The three-arm cohort starts at seed 9600. Interleave models and modes and balance all six arm orders over groups of six seeds. Preserve one-sided records, timing failures and the last incomplete block separately.

The planned primary comparison uses seeds 9600–9611. For each model and mode, report how many registered triples close and how many seeds are shared across modes. Keep a separate analysis of every complete triple collected before the wall-clock cutoff. Continue with consecutively numbered seeds while time permits. The decision to extend depends only on remaining allocation time. If the first twelve seeds do not all qualify, report the missing units and the observed subset explicitly.

The primary endpoint is the within-seed full-generation throughput ratio B/A for each mode and model. Also report C/B and C/A, cross-mode contrasts and observed counts meeting a 1% maximum loss and a 1% minimum gain. Treat those counts as descriptive. A near-zero median by itself cannot establish equivalence. Both models share one GPU and the same source corpus.

If a worker setup fails, retain its diagnostic output. Record any repaired source as a new immutable revision. Keep measurements obtained with different measurement protocols distinguishable. The server owns the runner and cutoff guard so client disconnection does not extend GPU use.
