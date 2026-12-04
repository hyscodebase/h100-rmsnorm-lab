# Hold the 256-request workload fixed and change decode dispatch

The initial large-batch timing seed showed a throughput loss with the candidate active in both phases. Register a new experiment with fresh inputs to distinguish two software changes on the same model and workload. Use the same pinned 256 requests (eight input tokens and 32 generated tokens) per generation, vLLM executable, GPU, memory policy and numerical criteria.

| Arm | Calls for the 2,048 prefill rows | Calls for the 256 decode rows |
| --- | --- | --- |
| stock | stock | stock |
| prefill only | candidate | stock |
| candidate | candidate | candidate |

Seed 4700 qualifies all three arms. The shadow pass must match both tensors at every eligible call and observe both registered row shapes. Each enabled arm must generate the same tokens and make its expected candidate calls. Then use timing seeds 4701–4703. Rotate the starting three-arm order once per seed and repeat it in reverse in the second half. Collect eight fixed generations in each period, preceded by one warm-up per arm. All timing seeds get an independent shadow check on their own prompts.

Use `prefill only / stock - 1` to estimate the prefill change and `candidate / prefill only - 1` to estimate the added effect of changing dispatch during decode. The timing measure is output tokens per wall second within the same loaded offline engine. Also preserve engine first-token and request latency. Multi-tenant traffic, production scheduling, newer runtimes, other GPUs and hardware causes are outside the scope.
