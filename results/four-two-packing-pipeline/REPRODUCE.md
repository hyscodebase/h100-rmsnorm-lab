# Offline evidence reproduction

Extract `output/bundles/four-two-packing-reproduction.zip` to a fresh directory and run:

```sh
python3 -B experiments/four-two-packing-pipeline/report.py --verify
```

The standard-library-only offline verifier audits every preserved source/pin/transport/compiled-artifact/record byte and reproduces the scientific CSV/JSON/Markdown exports. No.git/.lab/Git/SSH/compiler/GPU execution is required. It does not establish a new native run. The437MB current-C ELF is excluded; manifest/hash and actual native-load evidence are preserved. Native replay additionally needs the complete Git history and documented reviewed H100/Torch2.14+cu126/CUDA12.9 compiler environment.

A=four packing,B=two packing; C is an untimed exact reference. This is a repeated-source reset+norm composite, not serving speed or pure warp-count causality. All18 units/72periods pass output/source/graph/binary/headroom gates, but neither variant meets the chosen consistent5percent rule.57periods have incomplete NVML coverage. Static PTX sites are compiler-text counts, not dynamic instructions. Lifecycle envelopes are distinct from measured clock intervals. The original data remain frozen while a separately recorded exact-input cohort checks temporal consistency.
