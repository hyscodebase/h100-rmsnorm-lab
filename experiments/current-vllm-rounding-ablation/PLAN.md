# Current vLLM RMSNorm Rounding Ablation — registered finite protocol

This is a separate exact-output ablation for the BF16 normalization cast boundary. It has no timing or performance collection. At this source-freeze checkpoint, the plan is registered for16 exact-output units. No new-candidate GPU outcome exists yet. The external source pin, reviewed build manifest and all CPU/runtime gates are still required before execution.

## Candidate and scope

The baseline is the unmodified vLLM v0.34.0 `_C::fused_add_rms_norm` operator from upstream revision `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, using the reviewed current-source build manifest. The candidate is `late_round_kernel.fused_late_round`. Its new kernel file is pinned at the ablation source commit; its two unchanged update/reduction helpers are pinned at the historical source commit. The fixture origins remain pinned separately.

The candidate retains the historical BF16 residual update and the shuffle reduction. Its only intended arithmetic change relative to the original candidate is normalization: compute `z * scale`, multiply by FP32 weight, then round once to BF16 at the output store. The original candidate remains unchanged. Its helper modules are imported under their pinned identities; the original candidate entrypoint is not invoked by this study. This is a source-defined ablation, not a causal conclusion about the rejected campaign.

## Prerequisite gate

The completed negative predecessor is bound at publication `5a0b519a044391d70b076bdfec16a9eddcaa723c`, summary `results/current-vllm-qualification/summary.json` SHA-256 `8acfb012e5bd9b1770464efbaecbd941be3a20f58b094cdbe7fbf2774ef16a05`, with its final automated review. The gate requires its exact published bytes, all eight unique row/seed units closed by their supervisors, complete fixture/pass/call counters, eight numerical rejections and identical paired rechecks. This gate does not assume a causal explanation from mismatch totals. The new candidate-inclusive manifest passed actual H100 CPU source/build checks. Controller source and the external source pin must be published before the first numerical unit. The unchanged C ELF was not rebuilt.

The prior native-window study closure is separately retained and checked by the existing gate. The runtime driver guard, shared GPU lock, parent-death protection, supervisor, source/build checks and strict output gates remain in force.

## Registered finite grid

Rows are 256, 512, 1,024 and 2,048; width 4,096; BF16; epsilon `1e-6`. Fixtures are the eight existing frozen recipes: random, zero rows, cancellation, tiny, BF16 ties, BF16 denominator tie, weight rounding and signed zero. Each fixture receives two passes. Both the updated residual and normalized output require exact BF16 equality; mismatches are recorded for every fixture and do not enable timing.

Seeds 6500 and 6501 are intended to be matched against the completed original-candidate records. Before calling them matched, postprocessing must compare each row/seed fixture's preserved input hashes and baseline output hashes with the predecessor raw records; any mismatch is reported as a failed match, not silently paired. Seeds 6700 and 6701 are fresh confirmation seeds. These are four independent seed values across four row counts: 16 units total, with 16 baseline and 16 candidate calls per unit (256 calls per implementation). The matched records are a descriptive paired ablation; fresh seeds remain a separate confirmation set.

This protocol registers only the16 numerical units above; no current default-engine or performance claim is in scope. Timing remains disabled. The source pin is generated after committing the eight controller files, then published before any unit.

At registration, all9,108 upstream files passed the actual H100 source check, and the rebinding manifest passed actual CPU check-build with source identity SHA-256 `30138b1c5947cd6341ff96138a4b2dc5388c96f5ac5aaaead720ad4e8440c1ba` and manifest SHA-256 `dc65d3b05eb8ca397bc6eb3f5ad75125436939b894aa6e89a05a15a38561b51d`. See [actual preflight receipts](../../results/current-vllm-rounding-ablation/preflight/build.stdout.json). The selected C ELF SHA-256 remains `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`.
