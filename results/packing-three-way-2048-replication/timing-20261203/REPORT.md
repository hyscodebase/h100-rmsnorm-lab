# H100 timing campaign — 2026-12-03

## Outcome

The registered timing campaign completed **54/54 units (324/324 periods)** across 18 seeds (9701–9718) and pool sizes 1, 64, and 1152. Every unit passed the registered gate, closed its supervisor with return code 0, and retained 12 compiled-artifact hashes. Results are from the pinned H100 timing protocol at main revision `ce8c035c36d95b624812b0faefe348efea292bcb`. Progress and live H100 snapshots are in [SESSION.md](SESSION.md); raw per-unit records are gzip-compressed under `records/` and indexed in `campaign-summary.json`.

## GPU telemetry

Across **9,951 valid one-second NVML samples**, mean utilization was **99.987%**, mean power **485.58 W**, peak power **519.717 W**, peak sampled device memory **75,271 MiB**, and maximum temperature **51°C**. The PyTorch allocator peak was **72.11 GiB**. These are descriptive summaries of the recorded samples.

Full one-second telemetry coverage met the registered coverage rule for **94/324 periods**; **230/324 periods were partial or missing**. Missing samples were not imputed. Live `nvidia-smi` spot checks in SESSION.md are kept separate from per-period telemetry.

## Integrity and interpretation

All 54 canonical JSON records were re-read through the campaign's accepted-receipt validator before packaging. `campaign-summary.json` contains every original record SHA256 and each compressed-file SHA256, plus the immutable binding/config hashes. These timing and resource measurements do not by themselves establish performance claims outside the registered workload and pinned environment.

The public progress issue is [#155](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/155).
