# Current C exactness figure

`current-c-exactness.png` shows first-pass per-element mismatch percentages for all eight registered row/seed units and all eight fixtures. Both output panels share a0–27% color scale. Updated residuals are bit-exact in every cell; normalized outputs fail six fixtures in every unit. The64 same-input rechecks are not independent samples, and are not pooled into the figure. There is no timing or speedup result.

The figure was rendered and visually inspected after generation. `current-c-exactness.json` binds exact plotted values, raw summary SHA-256, plot source SHA-256 and PNG SHA-256. Regenerate with `python3 -B experiments/current-vllm-qualification/plot.py` after the offline report audit. The plot does not import a model runtime or query a GPU.
