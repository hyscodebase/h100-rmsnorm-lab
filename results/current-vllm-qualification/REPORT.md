# Current-vLLM exact-output qualification: completed negative result

All **8/8 registered units completed** with numerical rejection. 
The unchanged historical candidate did not pass the registered current eager C-operator compatibility gate. Completion of data collection is separate from passing numerical qualification.

There are **64 first-pass fixture comparisons** and 64 same-input rechecks: **128 baseline and 128 candidate norm invocations, 256 combined**. These counters are explicit implementation calls, not a profiler count of all CUDA kernels.

First-pass normalized-output mismatches total **40,228,532**; updated-residual mismatches total **0**. The matched recheck totals are reported separately and are not added as independent observations.

## Fixture results

| Fixture | First-pass cases passed / 8 | Normalized mismatches, first pass | Normalized mismatches, recheck | Residual mismatches, each pass |
|---|---:|---:|---:|---:|
| random | 0 / 8 | 8,134,899 | 8,134,899 | 0 / 0 |
| zero_rows | 0 / 8 | 4,073,023 | 4,073,023 | 0 / 0 |
| cancellation | 0 / 8 | 4,065,920 | 4,065,920 | 0 / 0 |
| tiny | 0 / 8 | 8,226,050 | 8,226,050 | 0 / 0 |
| bf16_ties | 0 / 8 | 7,864,320 | 7,864,320 | 0 / 0 |
| bf16_denominator_tie | 8 / 8 | 0 | 0 | 0 / 0 |
| weight_rounding | 0 / 8 | 7,864,320 | 7,864,320 | 0 / 0 |
| signed_zero | 8 / 8 | 0 | 0 | 0 / 0 |

All **64/64** fixture pairs have identical mismatch counts, first-difference records and baseline/candidate output hashes plus candidate cubin hashes across the two passes. This is a repeated binary-bound check, not an independent replication count.

## Complete row/seed matrix

| Rows | Seed | Outcome | Baseline / candidate calls | First-pass normalized mismatches | Passed fixtures |
|---:|---:|---|---:|---:|---:|
| 256 | 6500 | numerical_rejection | 16 / 16 | 1,338,395 | 2 / 8 |
| 256 | 6501 | numerical_rejection | 16 / 16 | 1,341,346 | 2 / 8 |
| 512 | 6500 | numerical_rejection | 16 / 16 | 2,685,879 | 2 / 8 |
| 512 | 6501 | numerical_rejection | 16 / 16 | 2,682,549 | 2 / 8 |
| 1024 | 6500 | numerical_rejection | 16 / 16 | 5,360,880 | 2 / 8 |
| 1024 | 6501 | numerical_rejection | 16 / 16 | 5,357,624 | 2 / 8 |
| 2048 | 6500 | numerical_rejection | 16 / 16 | 10,738,125 | 2 / 8 |
| 2048 | 6501 | numerical_rejection | 16 / 16 | 10,723,734 | 2 / 8 |

## Provenance and actual runtime observations

- Qualification controller revision: `01be2c872446208841418b3f046dc7610821b4ff`; all eight frozen controller files match the pin.
- Upstream: `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; historical candidate: `86988d5a23eba930d29f92610b1b46c10fff9508`.
- Source pin SHA256: `126d7c4d19d1529e91f445f96b4db5018afd018c1d83717ef9deb0758b309857`.
- Manifest SHA256: `b4410fc6934ad9f08e7b98137ecf39d2825fb358c66f7a6a09f022b3a6ed144b`.
- Reviewed extension SHA256: `86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a`.
- The single H100/driver and Torch/Python/Triton environment match the embedded reviewed manifest in every unit.
- The reviewed actual CUDA driver pathname-file hash and maps identity match in 24/24 stage observations; 0 observations contain CUDA stub paths. The runtime enforces 16 guards at the first two stages; the final stage is an additional recorded observation.
- The loaded extension mapping matches pathname/maps identity in 16/16 post-load/final observations.
- Other native-library metadata has **176 unavailable observations**, including container-inaccessible host-overlay `/raid/...` paths. There are 0 wholly unavailable stages. The raw failures remain preserved; full native-library backing-file coverage is not claimed.

Pathname-file hashes identify observed backing-file metadata, not mapped-memory bytes. The reporter cross-checks preserved hashes and does not newly read remote ELF/library bytes.

## Interpretation and limits

Fixtures with failure in every first-pass unit: `random`, `zero_rows`, `cancellation`, `tiny`, `bf16_ties`, `weight_rounding`. Fixtures passing every first-pass unit: `bf16_denominator_tie`, `signed_zero`. All registered fixtures remain in the decision. An exact updated residual does not override a failed normalized output.

Source inspection suggests differing BF16 rounding boundaries, but this is a hypothesis rather than a causal explanation established by these measurements. No adapted candidate or counterfactual rounding experiment was run. This result concerns the current eager C operator, not default compiled/native-IR or serving-engine behavior.

No latency, throughput, speedup, continuous GPU utilization, power, VRAM-peak or energy measurement was collected by this qualification. Point-in-time setup/device metadata does not establish campaign utilization. The all-eight-pass gate for the proposed performance follow-up is not met.

## Offline verification

```sh
python3 -B experiments/current-vllm-qualification/report.py --verify
```

The standard-library reporter verifies the complete matrix, supervisor closes, original public-CLI requests, raw SSH archives, extracted records/artifacts, transport receipts, source/manifest/pin bindings and driver observations. Its summary includes SHA256/size inventory for every transport file and other input it reads. It does not invoke Git, SSH, CUDA, Torch or Triton. Original Mac paths in the preserved config are historical metadata; they are not accessed.
