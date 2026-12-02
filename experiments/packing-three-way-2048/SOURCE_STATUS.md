# 2048-row three-backend source status

Status: the reviewed source and refreshed registered source pin are merged. The pin is bound to its exact publication commit, `957738e2cfd8e88fc72e735e87f5a68af1dc8764`. The H100 checkout is clean at `52972764b94b9431c9785b6bf0181e1470fb3261`; CPU/source/build admission passed. Fresh pilot seed 8600 is qualified and its complete bundle is merged in `b7d3e09c5b0327c1996d411c62eedf14ec65c731`. A pilot-derived `TIMING_PIN.json` is prepared and cross-checked against that exact published record; held-out timing remains blocked until the pin publication is merged.

The 512-row three-way cohort is bound as selection evidence by its published summary hash and merge commit. Its periods are not reused as 2048-row observations. The qualified C++ extension and both original Triton binaries retain their earlier publication identities.

The new runtime is a separate versioned path so the completed 512-row controller, source pin, timing pin, report, and raw records remain unchanged. It allocates 72 GiB plus 36 MiB of output storage, adds one BF16 sentinel row per slot/output, times the 2048-row graph, and checks full outputs plus prefix preservation and sentinels.

The fresh seed-8600 pilot passed the registered nine-condition calibration with 45 samples and derived 79 replays per held-out period; the maximum projected wall duration is 33.288 seconds. The pilot is calibration only, not held-out performance evidence. Its resource snapshots and telemetry limits are described in [`pilot/OBSERVATIONS.md`](../../results/packing-three-way-2048/pilot/OBSERVATIONS.md). The pilot evidence is public; the derived timing pin is the only open gate before the 18 held-out units can run one at a time.
