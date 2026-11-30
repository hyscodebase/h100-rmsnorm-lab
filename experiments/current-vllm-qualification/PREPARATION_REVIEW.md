# Model review of preserved engineering preparation

Audited Git object: `2be76e041d3916295594c2892903820800f33f7f`. This is a model review; it does not constitute human protocol approval. Checks read committed Git blobs and local files on CPU. No SSH, replay, package installation, Git mutation or GPU work was performed. Unpublished runner edits and `build/attempt1` are outside the published snapshot reviewed here.

No blocking integrity mismatch was found in the four published preparation phases.

| Phase | Verified SHA entries | Preserved tar archives | Members matching committed bytes |
| --- | ---: | ---: | ---: |
| Preflight | 13 | 1 | 8 |
| Toolchain bootstrap | 20 | 1 | 15 |
| Toolchain installation | 17 | 2 | 8 |
| Torch installation | 14 | 1 | 9 |

All 64 inventory entries matched their published payload bytes, with no duplicate entries or uncovered phase files. The four inventories and 64 payloads account for 68 committed phase files. All 40 archive members were regular files and matched the corresponding committed files. Working copies of these phase files also matched the snapshot at review time.

The preflight request's 14 input hashes matched their declared Git blobs at prototype `74cfaf92fc04a12b80a7bf02bdcf1f86d7f84a66` and native publication `f8b9d586509e809d1b8edb82cfdf5ed903b8c481`. Among those prototype inputs, the later audited preparation snapshot changes only `PLAN.md`; the executable/configuration inputs retain their measured bytes. The real Linux probe records SIGKILL wait status 9 and pre-arm refusal exit 23, private-lock release and completed cleanup. Its scope remains CPU process lifecycle behavior.

The 52 host-prefix and 49 CUDA-prefix entries matched their solver plans, requested explicit lists, install transaction URL/MD5 identities and installed URL lists. Every corrected verification row matched the solver SHA-256, recorded cached-archive SHA-256 and installed metadata SHA-256, with no duplicate or missing prefix/package identity. These are **101 prefix entries covering 93 distinct URL/SHA identities**. The preserved initial flat-cache lookup found zero archives; the corrected nested-cache record supplies the successful 101-row verification. The install transaction JSON contains no SHA-256 field and was not treated as one.

Torch provenance is internally consistent across the install command, official cu126 index, pip download URL/hash report, installed metadata, freeze output and import probe. The recorded wheel is `torch-2.14.0+cu126-cp312-cp312-manylinux_2_28_x86_64.whl`, with pip-recorded SHA-256 `e9922441cb2ed269742a46246840c53634ca963f8b0a38d30182c28b4e8388da`. The new interpreter reported Torch 2.14.0+cu126, Triton 3.8.0 and `cuda_initialized=false`. This establishes that CPU import observation, not operator correctness, CUDA execution or performance. The missing-NumPy warning remains preserved.

## Actionable findings

1. **Refresh the leading environment status.** `ENVIRONMENT_PREPARATION.md:3` still says Torch completion is unconfirmed, while its subsequent checkpoint correctly records the successful 20:10:26 UTC install. Lead with the latest confirmed installation/CPU-import state and retain the earlier checkpoint as chronology.
2. **Bind the tools actually selected after pip installation.** The initial Conda CMake 4.5.1 was superseded by pip CMake 4.4.5. Pip also supplied Ninja 1.13.2. Conda package metadata does not prove that its original executable files remain the active tools after pip writes into the same prefix. Build receipts and a later manifest must preserve actual executable paths and version outputs.
3. **Keep binary-hash review claims scoped to the preserved records.** The repository includes installer/verification records rather than the 93 distinct Conda archive binaries or Torch wheel bytes. This review recomputed hashes of all published records and cross-checked their recorded binary identities; it did not independently re-hash remote cached package/wheel bytes.

The local unpublished first configure receipt was inspected separately. It records failure at CUDA header/library discovery, including missing `CUDA_INCLUDE_DIRS`; no extension was built or loaded. GCC 13.4 and NVCC 12.6 version checks plus explicit compiler arguments do not establish a successful compiler pairing. Preserve that failed attempt and require a fresh successful configuration/build receipt before upgrading the build status. This working-tree observation is not attributed to commit `2be76e0`.

## Qualification boundary and planned counts

The published qualification plan has `registered=false`. No current-source operator correctness or performance conclusion follows from installation, package provenance, lifecycle testing or a CUDA-uninitialized Torch import.

The proposed grid is four row counts × two seeds × eight fixtures × two passes = **128 matched baseline/candidate pairs**, requiring **128 calls per implementation** and 256 operator calls in total. The 64 row/seed/fixture combinations are each checked twice. These are planned qualification counts; none is presented as executed by the preparation artifacts.
