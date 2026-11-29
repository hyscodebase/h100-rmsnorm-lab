# Batch size, VRAM residency and fused RMSNorm on one H100

The November 29 follow-up is collecting. 3 checkpoints have closed receipts. There are 0 valid scaled timing cases and 0 complete six-condition seeds.

## Continuation of the earlier comparison

The original nine-seed median difference between widths 4096 and 12288 was +0.871 pp. Across the 10 complete seeds now available it is +0.866 pp with 10 positive contrasts. Seed 4210 spans the two collection windows.

## Scaled projection throughput

Rates and relative gains below are medians across the available independent timing seeds for each shape. VRAM percentage is the median of the per-case in-period NVML medians. Active tensor bytes cover both inputs, intermediates, outputs and weights. The retained four-output correctness references are separate device allocations.

| Rows | Output width | Seeds | Split, M rows/s | Fused, M rows/s | Gain | Positive / ≥1% | Active tensors GiB | Reference GiB | NVML residency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Resource observations

The union of remote checkpoint intervals covers 11.60 minutes. The 12 coordinated CUDA periods total 9.66 minutes. Their 560 observed sensor samples give median GPU activity 100.0%, median power 698.8 W and peak VRAM 18.16 GiB. Peak sampled power was 703.1 W and peak temperature was 58 °C.

Setup, validation and host transfers are included in process wall time. Qualification-only samples have their own markers in the export. The 24-second scaling protocol and the matched 48-second continuation are recorded separately in the unit table.

[Protocol](../../experiments/vram-scaling/PLAN.md) · [Source pin](source-pin.json) · [Units and hashes](units.csv) · [Backend periods](periods.csv) · [Device samples](device-samples.csv) · [Machine-readable summary](summary.json)
