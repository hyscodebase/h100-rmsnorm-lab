# Pre-execution review: current-C exact-output qualification

This is an automated root review plus independent GPT-6 Luna source/build review. It is not a human review, numerical GPU result or performance finding.

The actual full official `_C_stable_libtorch` configure/build/install receipts closed successfully. All9,108 tracked files of upstream `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` passed the strict CPU source check at the actual build checkout. The original build ELF is437,395,744bytes with SHA-256 `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`. Source identity SHA-256 is `311aa016f50696aa68a55f66bc5995007109607776cf7b25dd4a585c4d5315da`.

The reviewed final [manifest](../../results/current-vllm-qualification/BUILD_MANIFEST.json) SHA-256 is `b4410fc6934ad9f08e7b98137ecf39d2825fb358c66f7a6a09f022b3a6ed144b`. Actual remote CPU `check-build` passed with that manifest; the earlier manifest and its check receipt are historical separate records. The lane is custom NVCC12.9.86 / GCC13.4 / CUB200802 with Torch2.14.0+cu126 and driver550.144.03. It is an eager C-operator comparison, with no default Inductor or full-engine claim.

The actual RMSNorm command targets only `compute_90,code=sm_90`. Exact weighted BF16 vector8 symbols and SASS are retained. No exact RMSNorm PTX entry exists in the successful full-module dump, which is explicitly recorded as unavailable. Block256/vector8 is a reviewed source-derived expectation for the registered shapes/alignment, not a dynamic launch trace.

Prefixed readelf found a toolkit `lib/stubs` search entry in the unchanged build RPATH. Actual canonical-path ldd resolved the system driver without missing libraries. The registered worker imports Torch and queries the device before loading the extension; before any numerical fixture, it checks actual native maps after both stages. It requires the reviewed real host-driver backing file and maps/stat identity, and rejects any actually mapped stub. This deliberate runtime/provenance gate is covered by11 synthetic CPU tests. Other library-map metadata remains observational.

Root ran all72 CPU tests after registration and guard updates: all passed in13.708seconds. These tests include fabricated negative cases, local upstream/helper checks, supervisor lifecycle, transport/resume and exporter metadata checks; they do not substitute for numerical qualification. The separately observed Linux parent-death/race preflight is preserved.

Registration binds Issue84, native publication `f8b9d586509e809d1b8edb82cfdf5ed903b8c481`, its exact summary hash and its final review. The eight controller files must be committed and externally pinned before publication/first GPU unit. The finite campaign runs eight units and preserves both first-pass and post-codegen exactness checks for every fixture. Ordinary bit mismatches continue the entire grid; runtime/provenance, driver, pointer or immutable-weight errors abort and preserve partial evidence. No performance study is authorized by this qualification protocol.

Conclusion at source freeze: ready for guarded numerical execution after exact remote synchronization and source-pin verification. Any runtime failure remains a separate observed rejection and must be investigated before a further campaign.
