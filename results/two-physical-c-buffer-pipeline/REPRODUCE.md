# Portable offline reproduction

Extract `output/bundles/two-physical-current-c-reproduction.zip` to a fresh directory. From the extracted root, run:

```sh
python3 -B experiments/two-physical-c-buffer-pipeline/report.py --verify
```

This standard-library-only check reads preserved source/pins, original transport archives and receipts, actual compiled artifacts and raw timing/numerical/resource records; it regenerates every scientific CSV/JSON/Markdown export byte-for-byte. Reconciliation additionally checks the original failed SSH bytes, the exact later read-only command and both inventories. It performs no Git/SSH, compiler, CUDA or native-library execution. The extraction does not require `.git` or `.lab`; historical absolute paths remain metadata.

The ZIP is an offline evidence audit, not a native GPU rerun. The437MB current-C ELF is not bundled; its pinned hash, manifest and actual-load evidence are retained. Native replay additionally needs the complete published Git history, unchanged ELF86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a, pristine upstream62d4bc3c7e33b1b6c906e233e6af2d3506c482ca, the documented Torch2.14/cu126 plus CUDA12.9 compiler environment and reviewed host configuration/shared-lock gates. No source-only or archive check proves a new GPU execution.

The dataset contains18 registered fresh seed/pool units and72 periods. All output gates pass, but no pool meets the chosen5% gain criterion; C is retained. NVML point samples have coverage gaps and do not establish energy savings or whole-session utilization. Every source is the same for all held-out units. The frozen PLAN prose typo is disclosed in COLLECTOR_SCOPE.md. Separate historical warp-count campaigns are not a causal comparison.
