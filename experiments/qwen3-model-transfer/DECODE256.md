# Supplemental Qwen3 large decode batch

The primary plan limits simultaneous sequences to 32, below the Triton candidate's minimum of 256 rows. Its decode steps keep the shipped kernel. This separately registered stress case asks whether changing the operation still matches outputs and improves offline generation when it also runs in decode.

Generate 32 tokens for 256 simultaneous requests with eight input tokens per request (2,048 prefill tokens in total). Set `max_num_seqs` to 256 and leave all other model, NVML and runner controls unchanged. This case uses short synthetic prompts to isolate a large batch, independent of the primary workload suite. Do not describe the comparison with smaller cases as a single-factor batch-size ablation because prompt length and output length differ.

Use seed 4600 to qualify. In addition to bitwise shadow checks on both outputs and matching generated tokens, demand a nonzero number of eligible 256-row RMSNorm calls during generation. Then use seeds 4601–4603 with the same eight repetitions per period, ABBA/BAAB order and exactness checks. Report the counts of 256-row and other eligible calls and any fallback. Retain the four primary cases and their original source identity separately.
