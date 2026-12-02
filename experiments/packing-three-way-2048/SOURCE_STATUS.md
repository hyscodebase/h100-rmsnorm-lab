# 2048-row three-backend source status

Status: reviewed source and registered source pin are merged. The pin is bound to its exact publication commit, `ea219b1f093cf52eba42571a76c03171094ee865`; host checkout and CPU/source/build admission remain pending.

The 512-row three-way cohort is bound as selection evidence by its published summary hash and merge commit. Its periods are not reused as 2048-row observations. The qualified C++ extension and both original Triton binaries retain their earlier publication identities.

The new runtime is a separate versioned path so the completed 512-row controller, source pin, timing pin, report, and raw records remain unchanged. It allocates 72 GiB plus 36 MiB of output storage, adds one BF16 sentinel row per slot/output, times the 2048-row graph, and checks full outputs plus prefix preservation and sentinels.

No new graph capture, GPU execution, numerical result, memory admission, telemetry coverage, or timing claim has yet been established. Required next gates: exact H100 checkout preparation, CPU/source/build admission, positive fresh pilot, and published timing pin.
