# Current-vLLM normalization-rounding ablation: completed exact-output grid

All **16/16 registered units completed**; 0 were numerical rejections. 
The late-rounding candidate passed the registered current eager C-operator compatibility gate. Completion of data collection is separate from passing numerical qualification.

There are **128 first-pass fixture comparisons** and 128 same-input rechecks: **256 baseline and 256 candidate norm invocations, 512 combined**. These counters are explicit implementation calls, not a profiler count of all CUDA kernels.

First-pass normalized-output mismatches total **0**; updated-residual mismatches total **0**. The matched recheck totals are reported separately and are not added as independent observations.

## Fixture results

| Fixture | First-pass cases passed / 16 | Normalized mismatches, first pass | Normalized mismatches, recheck | Residual mismatches, each pass |
|---|---:|---:|---:|---:|
| random | 16 / 16 | 0 | 0 | 0 / 0 |
| zero_rows | 16 / 16 | 0 | 0 | 0 / 0 |
| cancellation | 16 / 16 | 0 | 0 | 0 / 0 |
| tiny | 16 / 16 | 0 | 0 | 0 / 0 |
| bf16_ties | 16 / 16 | 0 | 0 | 0 / 0 |
| bf16_denominator_tie | 16 / 16 | 0 | 0 | 0 / 0 |
| weight_rounding | 16 / 16 | 0 | 0 | 0 / 0 |
| signed_zero | 16 / 16 | 0 | 0 | 0 / 0 |

All **128/128** fixture pairs have identical mismatch counts, first-difference records and baseline/candidate output hashes plus candidate cubin hashes across the two passes. This is a repeated binary-bound check, not an independent replication count.

## Complete row/seed matrix

| Rows | Seed | Outcome | Baseline / candidate calls | First-pass normalized mismatches | Passed fixtures |
|---:|---:|---|---:|---:|---:|
| 256 | 6500 | qualified | 16 / 16 | 0 | 8 / 8 |
| 256 | 6501 | qualified | 16 / 16 | 0 | 8 / 8 |
| 256 | 6700 | qualified | 16 / 16 | 0 | 8 / 8 |
| 256 | 6701 | qualified | 16 / 16 | 0 | 8 / 8 |
| 512 | 6500 | qualified | 16 / 16 | 0 | 8 / 8 |
| 512 | 6501 | qualified | 16 / 16 | 0 | 8 / 8 |
| 512 | 6700 | qualified | 16 / 16 | 0 | 8 / 8 |
| 512 | 6701 | qualified | 16 / 16 | 0 | 8 / 8 |
| 1024 | 6500 | qualified | 16 / 16 | 0 | 8 / 8 |
| 1024 | 6501 | qualified | 16 / 16 | 0 | 8 / 8 |
| 1024 | 6700 | qualified | 16 / 16 | 0 | 8 / 8 |
| 1024 | 6701 | qualified | 16 / 16 | 0 | 8 / 8 |
| 2048 | 6500 | qualified | 16 / 16 | 0 | 8 / 8 |
| 2048 | 6501 | qualified | 16 / 16 | 0 | 8 / 8 |
| 2048 | 6700 | qualified | 16 / 16 | 0 | 8 / 8 |
| 2048 | 6701 | qualified | 16 / 16 | 0 | 8 / 8 |

## Reused and fresh seed cohorts

| Cohort | Seeds | Units | Numerical grid passed | First-pass normalized / residual mismatches | Baseline / candidate calls |
|---|---|---:|---|---:|---:|
| matched_seed_values | 6500, 6501 | 8 | True | 0 / 0 | 128 / 128 |
| fresh_seed_values | 6700, 6701 | 8 | True | 0 / 0 | 128 / 128 |

The 6500/6501 seed values are reused for a proposed paired ablation; 6700/6701 are fresh confirmation seed values. These labels do not make repeated passes or the single GPU independent samples.

## Authenticated predecessor matching

Paired-comparison admission: **True**. Input-hash triplets match in 64/64 fixture cases; baseline-output hash pairs match in 128/128 passes. Each output pair covers both normalized output and updated residual. Predecessor raw SHA256/size must match its reviewed summary inventory before any paired claim.

The reference identity checks require the same C-extension bytes, upstream source, software/toolchain, GPU/driver and build-evidence descriptors. When those checks pass, the manifest difference is limited to candidate-inclusive source binding and explanatory metadata, with no changed C binary/build evidence. A failed reference check blocks paired interpretation and remains visible in the summary. Whole candidate source identities and manifest hashes are not required to be equal.

| Fixture | Pass | Paired cases | Original normalized mismatches | Late-rounding normalized mismatches | Original / late residual mismatches |
|---|---:|---:|---:|---:|---:|
| random | 0 | 8 | 8,134,899 | 0 | 0 / 0 |
| random | 1 | 8 | 8,134,899 | 0 | 0 / 0 |
| zero_rows | 0 | 8 | 4,073,023 | 0 | 0 / 0 |
| zero_rows | 1 | 8 | 4,073,023 | 0 | 0 / 0 |
| cancellation | 0 | 8 | 4,065,920 | 0 | 0 / 0 |
| cancellation | 1 | 8 | 4,065,920 | 0 | 0 / 0 |
| tiny | 0 | 8 | 8,226,050 | 0 | 0 / 0 |
| tiny | 1 | 8 | 8,226,050 | 0 | 0 / 0 |
| bf16_ties | 0 | 8 | 7,864,320 | 0 | 0 / 0 |
| bf16_ties | 1 | 8 | 7,864,320 | 0 | 0 / 0 |
| bf16_denominator_tie | 0 | 8 | 0 | 0 | 0 / 0 |
| bf16_denominator_tie | 1 | 8 | 0 | 0 | 0 / 0 |
| weight_rounding | 0 | 8 | 7,864,320 | 0 | 0 / 0 |
| weight_rounding | 1 | 8 | 7,864,320 | 0 | 0 / 0 |
| signed_zero | 0 | 8 | 0 | 0 | 0 / 0 |
| signed_zero | 1 | 8 | 0 | 0 | 0 / 0 |

## Provenance and actual runtime observations

- Qualification controller revision: `14b340fc7fe75f852e2b1692d0efc148ab8097fd`; all eight frozen controller files match the pin.
- Upstream: `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; ablation candidate: `cd6421b16992a4a783fef5e46beca882c94ab75c`.
- Source pin SHA256: `895d0be1e11e401e8d9577e9b7ff3f08c252d7fc7991edff59ea7269f7cd58a6`.
- Manifest SHA256: `dc65d3b05eb8ca397bc6eb3f5ad75125436939b894aa6e89a05a15a38561b51d`.
- Reviewed extension SHA256: `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`.
- The single H100/driver and Torch/Python/Triton environment match the embedded reviewed manifest in every unit.
- The reviewed actual CUDA driver pathname-file hash and maps identity match in 48/48 stage observations; 0 observations contain CUDA stub paths. The runtime enforces 32 guards at the first two stages; the final stage is an additional recorded observation.
- The loaded extension mapping matches pathname/maps identity in 32/32 post-load/final observations.
- Other native-library metadata has **352 unavailable observations**, including container-inaccessible host-overlay `/raid/...` paths. There are 0 wholly unavailable stages. The raw failures remain preserved; full native-library backing-file coverage is not claimed.

Pathname-file hashes identify observed backing-file metadata, not mapped-memory bytes. The reporter cross-checks preserved hashes and does not newly read remote ELF/library bytes.

## Interpretation and limits

Fixtures with failure in every first-pass unit: none. Fixtures passing every first-pass unit: `random`, `zero_rows`, `cancellation`, `tiny`, `bf16_ties`, `bf16_denominator_tie`, `weight_rounding`, `signed_zero`. All registered fixtures remain in the decision. An exact updated residual does not override a failed normalized output.

This study tests a source-defined intervention that retains the historical residual update/reduction helpers and delays normalization rounding until the final BF16 store. Authenticated matched outcomes describe whether this change repairs exactness on the observed fixtures; they do not establish a sole cause, isolate every compiler/reduction effect, or establish default compiled/native-IR or serving-engine behavior.

No latency, throughput, speedup, continuous GPU utilization, power, VRAM-peak or energy measurement was collected by this qualification. Point-in-time setup/device metadata does not establish campaign utilization. Prerequisites for separate future performance-protocol review: **True**. This requires all 16 numerical units and all predecessor matches; it never authorizes or launches a performance study.

## Offline verification

```sh
python3 -B experiments/current-vllm-rounding-ablation/report.py --verify
```

The standard-library reporter verifies the complete matrix, supervisor closes, original public-CLI requests, raw SSH archives, extracted records/artifacts, transport receipts, source/manifest/pin bindings and driver observations. Its summary includes SHA256/size inventory for every transport file and other input it reads. It does not invoke Git, SSH, CUDA, Torch or Triton. Original Mac paths in the preserved config are historical metadata; they are not accessed.
