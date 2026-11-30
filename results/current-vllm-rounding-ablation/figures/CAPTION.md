# Authenticated rounding-ablation figure

The three columns compare the original candidate on repeated inputs, the final-round candidate on authenticated repeated inputs, and the final-round candidate on fresh seed values. Every column contains eight row/seed units. Values are pooled first-pass normalized-output element mismatch percentages; the two corrected-candidate columns are zero in every fixture. Updated residuals are exact in all three groups. Same-input rechecks are not added as independent samples, and no speedup is shown.

The PNG was rendered and visually inspected. The JSON sidecar binds both source summaries, the plotted values, plot-source SHA-256 and PNG SHA-256. Regenerate with `python3 -B experiments/current-vllm-rounding-ablation/plot.py` after the offline audit.
