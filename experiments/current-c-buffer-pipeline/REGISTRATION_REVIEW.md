# Pipeline registration review

Preparation source: `aec2355` (registered=false). The root reviewed allocation, pointer separation, bounded all-slot checks, reset-before-each-normalization, graph inspection and timing stream ownership. A separate GPT-6 Luna agent reviewed protocol/coordinator admission, including rejection of a negative, failed-gate or nonzero-close pilot before held-out timing. This is model-assisted internal review, not human review.

The preparation CPU suite passed 47 tests (15 runtime, 6 protocol, 12 coordinator, 14 lifecycle). The timed CUDA events and all graph replays now share the same explicit current stream; fake-stream tests check replay ownership and exception restoration. Aggregate bit-exact flags are only earned after all actual checks finish. CPU tests are engineering fixtures, not H100 evidence.

The workload is fixed before the first pipeline GPU call: BF16 2048 x 4096, four full output pools totaling 72 GiB, active prefix 1/64/1152, 1152 reset-plus-normalization pairs and an expected 2304-node serial graph. Source X/R/weight stay immutable. No automatic pool shrink is allowed. Both outputs in every active slot are compared to a fresh current-C reference before and after each measured period.

The exact positive 16-unit predecessor, matched audit, unchanged current-C ELF and candidate are pinned in plan.json. This review does not establish pipeline graph topology, H100 exactness, throughput, utilization or successful allocation. Actual CPU-only preparation on the H100 must pass before the pilot. A positively closed seed-6600 pilot must be published and an external TIMING_PIN frozen before any held-out timing.

The external PIPELINE_PIN binds the nine actual controller files at a full Git revision. It is deliberately not hashed inside its own plan, avoiding a reference cycle. Original qualification and rounding-study controllers, reports and scientific summaries stay immutable.
