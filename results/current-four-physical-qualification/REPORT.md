# Four-physical-warp current-vLLM exact-output qualification

Dataset state: **complete**; observed units: **16/16**; exact-output qualification passed: **True**.
This is a numerical qualification only. It is not a timing or serving-engine result.

The study recorded 128 first-pass comparisons and 128 same-input rechecks: 256 C-baseline calls and 256 four-physical candidate calls, 512 total.
First-pass normalized-output mismatches: **0**; residual mismatches: **0**. Rechecks are summarized separately, not counted as independent observations.

## Per-fixture results

| Fixture | First-pass exact cases / 16 | Normalized mismatches | Residual mismatches |
|---|---:|---:|---:|
| random | 16 / 16 | 0 | 0 |
| zero_rows | 16 / 16 | 0 | 0 |
| cancellation | 16 / 16 | 0 | 0 |
| tiny | 16 / 16 | 0 | 0 |
| bf16_ties | 16 / 16 | 0 | 0 |
| bf16_denominator_tie | 16 / 16 | 0 | 0 |
| weight_rounding | 16 / 16 | 0 | 0 |
| signed_zero | 16 / 16 | 0 | 0 |

## Row/seed units

| Rows | Seed | Status | C / candidate calls | First-pass normalized mismatches | Passed fixtures / 8 |
|---:|---:|---|---:|---:|---:|
| 256 | 6500 | qualified | 16 / 16 | 0 | 8 |
| 256 | 6501 | qualified | 16 / 16 | 0 | 8 |
| 256 | 6900 | qualified | 16 / 16 | 0 | 8 |
| 256 | 6901 | qualified | 16 / 16 | 0 | 8 |
| 512 | 6500 | qualified | 16 / 16 | 0 | 8 |
| 512 | 6501 | qualified | 16 / 16 | 0 | 8 |
| 512 | 6900 | qualified | 16 / 16 | 0 | 8 |
| 512 | 6901 | qualified | 16 / 16 | 0 | 8 |
| 1024 | 6500 | qualified | 16 / 16 | 0 | 8 |
| 1024 | 6501 | qualified | 16 / 16 | 0 | 8 |
| 1024 | 6900 | qualified | 16 / 16 | 0 | 8 |
| 1024 | 6901 | qualified | 16 / 16 | 0 | 8 |
| 2048 | 6500 | qualified | 16 / 16 | 0 | 8 |
| 2048 | 6501 | qualified | 16 / 16 | 0 | 8 |
| 2048 | 6900 | qualified | 16 / 16 | 0 | 8 |
| 2048 | 6901 | qualified | 16 / 16 | 0 | 8 |

## Matched eight-warp predecessor

C-reference match: **True** across 64/64 shared-input triplets and 128/128 two-output baseline hash pairs.
Four-physical candidate exact on this matched subset: **True**. Candidate mismatches are preserved even when the C-reference pairing is valid.
A valid C-reference match requires predecessor raw-record authentication, identical source/environment/schema and tensor contract, same input hashes, and identical hashes for both C-baseline outputs. Candidate output equality is a separate numerical outcome.

| Fixture | Pass | Cases | Eight-warp norm mismatches | Four-physical norm mismatches | Eight-warp residual | Four-physical residual |
|---|---:|---:|---:|---:|---:|---:|
| random | 0 | 8 | 0 | 0 | 0 | 0 |
| random | 1 | 8 | 0 | 0 | 0 | 0 |
| zero_rows | 0 | 8 | 0 | 0 | 0 | 0 |
| zero_rows | 1 | 8 | 0 | 0 | 0 | 0 |
| cancellation | 0 | 8 | 0 | 0 | 0 | 0 |
| cancellation | 1 | 8 | 0 | 0 | 0 | 0 |
| tiny | 0 | 8 | 0 | 0 | 0 | 0 |
| tiny | 1 | 8 | 0 | 0 | 0 | 0 |
| bf16_ties | 0 | 8 | 0 | 0 | 0 | 0 |
| bf16_ties | 1 | 8 | 0 | 0 | 0 | 0 |
| bf16_denominator_tie | 0 | 8 | 0 | 0 | 0 | 0 |
| bf16_denominator_tie | 1 | 8 | 0 | 0 | 0 | 0 |
| weight_rounding | 0 | 8 | 0 | 0 | 0 | 0 |
| weight_rounding | 1 | 8 | 0 | 0 | 0 | 0 |
| signed_zero | 0 | 8 | 0 | 0 | 0 | 0 |
| signed_zero | 1 | 8 | 0 | 0 | 0 | 0 |

## Boundaries

Candidate cubin identities observed: 1. Per-unit compilation metadata is in `summary.json`; this report does not assume a specific register or spill count.
The C ELF hash is linked through the source-pinned manifest and predecessor publication; this offline report does not re-read remote ELF bytes. Runtime library maps are recorded worker observations, not mapped-memory hashes. No timing, speedup, utilization, power, VRAM peak, energy, default compiled-engine dispatch, or model-serving result is claimed.
The summary records every input file’s SHA-256 and size. This audit uses local bytes only and invokes no Git, SSH, Torch, Triton, CUDA, or GPU.
