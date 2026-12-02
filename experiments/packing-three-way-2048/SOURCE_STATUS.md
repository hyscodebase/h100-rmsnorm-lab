# 2048-row three-backend source status

Status: prospective design only; `design.json` is unregistered and all GPU entry points must fail closed.

The 512-row three-way cohort is bound as selection evidence by its published summary hash and merge commit. Its periods are not reused as 2048-row observations. The qualified C++ extension and both original Triton binaries retain their earlier publication identities.

The new runtime is a separate versioned path so the completed 512-row controller, source pin, timing pin, report, and raw records remain unchanged. It allocates 72 GiB plus 36 MiB of output storage, adds one BF16 sentinel row per slot/output, times the 2048-row graph, and checks full outputs plus prefix preservation and sentinels.

No new graph capture, GPU execution, numerical result, memory admission, telemetry coverage, or timing claim has yet been established. Required next gates: focused source review, CPU-only checks, merge, source-pin publication/binding, exact H100 checkout preparation, positive fresh pilot, and published timing pin.
