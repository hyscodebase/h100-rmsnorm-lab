# CPU-only inventory review

An independent GPT-6 Luna model review and the coordinating agent ran the three
private completion-gate regressions. They passed without a host/device query,
Torch import, installation, build or GPU execution. The coordinator also checked
that the actual partial native summary was refused before metadata commands.
These are engineering checks, not environment qualification or human review.

The collector checks the expected completed 16-timing/four-qualification native
summary and its supplied SHA before querying Linux, tools, disk or devices.
Its publication commit is format-checked only: the caller must first run the
native raw reporter with `--verify`, verify that commit actually exists and is
published, and compare the summary bytes with its Git blob. The output makes
`publication_git_verified=false` explicit because the remote collector cannot
establish that local Git history itself.

The collector records host/device identity and running compute applications;
it does not enforce an assigned UUID, one H100 or an idle GPU. The caller must
review those fields before preparing a new environment. Output is labeled
`inventory_only` and `assigned_device_verified=false`, independently of any
later build or numerical gate.

Each fixed metadata command has a 15-second subprocess timeout and uses an
argument vector. Text in the JSON is truncated to 16 KiB after capture, while
its original byte count and SHA are retained. This is a truncated report,
not a strict memory bound on subprocess output. Tests exercise completion
validation and the pre-query rejection path; real host collection remains
unexecuted.
