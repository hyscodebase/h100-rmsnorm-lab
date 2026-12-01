# Draft paired row-size comparison of exact packing variants

**Registered prospectively in Issue110; execution still requires a literal14-file source pin and exact-byte native capability. No GPU proof exists for this source yet.** This prospective controller/runtime/offline reporter is conditional on the completed, audited direct4-vs2 study. It is prepared in a separate worktree while the active exact-input repeat source remains frozen.

## Question

Does the relative throughput of the qualified four- and two-physical packing variants change between512 and2048 rows when both sizes and both variants are measured inside each seed/pool unit? Both original qualifications already include these row sizes and require the same original candidate PTX/cubin/resource identities. This is a paired workload-size interaction, not an isolated occupancy or warp-count mechanism.

## Controlled storage and input relation

Keep the same four full `[1152,2048,4096]` BF16 output tensors, totaling72GiB, and active pools1/64/1152. A is four packing, B two packing; current C is an untimed exact reference only. Generate one full2048-row immutable X/R source and shared weight per seed.512-row graphs use exactly the first512 source/output rows at each existing slot's64-bit base pointer, leaving the tail untouched. Prefix and full views intentionally alias their parent tensors; different backends/source/reference tensors remain disjoint. This alias relationship must be checked explicitly.

Before timing, both full-size graphs must initialize/normalize every active slot of both backends. Every later period uses fresh current-C full2048-row references and compares the entire2048-row active outputs for both backends before and after the timed period, even for512-row graphs. Rowwise outputs for the prefix must match both source sizes and the unchanged tail must stay exact. This keeps validation traffic fixed across sizes. Full source hashes and pointers remain unchanged; comparison temporary memory<=64MiB. Preserve original4GiB headroom and refuse automatic pool shrink.

Reset remains an8-warp integer bit-copy kernel, restricted to contiguous per-slot512- or2048-row views. No whole-pool32-bit indexing. Separate reset artifacts and prefix copy exactness must be collected for both row sizes; the historical full-size reset identity must still match. Candidate source is never rewritten or retuned; original candidate PTX/cubin/resource gates are mandatory after warmup/capture for both sizes.

## Prospective schedule

Each captured graph has1152serial reset+norm pairs,2304kernel nodes and2303edges. Capture2sizes×2backends for the active pool with one stream and the explicitly scoped Python R8/blocking-event collector. Pilot7800 collects five one-R8 samples at all12conditions. Derive a separate fixed burst count per row size from all six backend/pool medians so each size's fastest projected event period>=30s and slowest projected wall<=90s. Publish every pilot observation and both fixed counts before timing. Different sizes may perform different call counts; within a given size all backends/pools use the same frozen work.

Fresh7801..7806×3pools gives18units and144periods. Each unit measures both sizes, fourABBA/BAAB periods per size. The explicit schedule in design.json, embedded verbatim in plan.json, balances marginal size order and backend order; it is not described as a fully orthogonal factorial design. Deadlines remain900s+30s cleanup; errors preserve checkpoints and stop future submission. No second GPU job overlaps the active preceding study. Both per-size reset codegen identities are frozen from the actual pilot and required in every held-out worker and accepted transport. Original2048-row reset cubin952f66b8c4627750e50d29c347ab49728e1e34f9398a101551891493f402375b must remain unchanged.

## Analysis and interpretation

Record paired B/A event and wall norm-row throughput at each size and the within-unit ratio `(B/A512)/(B/A2048)`. Preserve every seed and both clocks. The ordinary5% consistent engineering preference rule stays per size/pool, including exactness, headroom and complete telemetry; no serving default changes. Interactions are descriptive, with no independent-sample CI. Row count simultaneously changes launch grid, reset work and active working set; no hardware counter or isolated cache/occupancy causal claim is justified. Constant72GiB allocation does not mean constant active traffic.
