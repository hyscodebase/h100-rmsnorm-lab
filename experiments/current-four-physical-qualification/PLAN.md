# Four physical warps: exact-output qualification

This is an isolated numerical qualification, not a benchmark. It is registered for sixteen finite units after literal controller/source/build pins and actual H100 admission pass. No GPU outcome exists for the new candidate at this source freeze.

## Question and scope

Does a four-physical-warp implementation, arranged to produce the same eight logical reduction partials as the current exact candidate, match the reviewed current vLLM C operator bit for bit? The candidate changes physical warp count and chunk mapping; it preserves a final-only BF16 normalization cast. This study does not claim speed, energy, engine-default dispatch, or algorithmic novelty.

The unchanged baseline is the reviewed vLLM v0.34.0 `_C::fused_add_rms_norm` extension (upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, ELF SHA-256 `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`). Its build-manifest `dispatch_expectation` remains the reviewed C-baseline descriptor: aligned BF16, block size 256, vector width 8, and proof-before-GPU. It is not changed to describe the Triton candidate.

The new candidate is `candidate_kernel.fused_four_physical_late_round`, source-pinned in its own commit. It imports only historical `_updated`; the four-chunk mapping, square-sum and ordered shuffle implementation are local source. Candidate launch expectations are recorded separately: 4 physical warps, 8 logical warp groups, 4 chunks of 8 elements per physical thread (32 elements total), and FP fusion disabled. Runtime code-generation evidence must report four warps. The candidate launch settings are not build-manifest dispatch metadata. It rounds normalization once at the final BF16 store. Source similarity does not establish compiled arithmetic identity.

## Predecessor gates

Before runtime imports, the worker must authenticate the published 16-unit positive rounding-ablation summary at `results/current-vllm-rounding-ablation/summary.json` and its source pin plus standalone matched-predecessor audit. Require exact publication/revision/hash identity, 16/16 closed qualified units, zero bit mismatches for both outputs, repeated-pass agreement, expected counts, and `matched_predecessor.all_matched=true` with the standalone audit equal to the nested summary evidence. The predecessor confirms that the current C baseline and corrected eight-warp candidate agreed over the tested matrix; it does not establish the new four-warp candidate's correctness.

The plan also retains the authenticated completed negative current-C comparison and native-study closure as chained provenance. The original source files and studies remain immutable.

## Matrix and gates

Rows: 256, 512, 1024 and 2048; width 4096; BF16; epsilon 1e-6. Seeds 6500 and 6501 are the matched predecessor seeds; 6900 and 6901 are fresh seeds. Run eight existing fixtures, two passes each, 16 row/seed units total. Compare current C and candidate outputs exactly for normalized output and updated residual. Preserve both output hashes, candidate PTX/cubin identity, 4-warp code-generation metadata, input/weight immutability and pointer/alias checks. Any mismatch is a qualification failure; no tolerance is permitted. No timing or performance collection occurs.

Each unit requires 16 baseline and 16 candidate operator invocations. Across the study this is 256 calls per implementation, 512 combined calls; 128 first-pass fixture comparisons and 128 matched rechecks. Qualification and dispatch claims remain limited to this source, operator, environment, shape/fixture matrix and reviewed manifest. A later performance study would require a separate review and registration.
