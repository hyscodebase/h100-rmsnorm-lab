# Counter-access metadata, 2026-12-02

This is a read-only permission snapshot after the 18-unit current-C cohort closed. No CUDA/NVML query, Nsight run, counter collection, driver change or permission change occurred. Raw request, stdout/stderr and hash-bound receipt are retained in [20261202T112658](20261202T112658/receipt.json). The repeatable collector is [read_only.py](../../analysis/counter-access-audit/read_only.py).

Observed on the assigned server: driver 550.144.03, `RmProfilingAdminOnly: 1`, effective UID 0, and UID/GID mapping `0 231072 65536`. `CAP_SYS_ADMIN` appears in the current namespace's effective mask. `ncu` is absent from this noninteractive PATH; that does not establish that no profiler exists anywhere. Native HEAD remained `82cab157490e64069eab3cf0f3d5d1baf1bbd888`, and the supervised shared lock was free after collection.

The UID map shows that namespace UID 0 maps to parent UID 231072. Namespace-local capabilities do not by themselves establish privileges over host resources. [Linux user namespace documentation](https://man7.org/linux/man-pages/man7/user_namespaces.7.html)

NVIDIA documents host-side profiling enablement or appropriate administrative/container privileges for restricted counters. Our snapshot therefore **does not prove host counter authorization**. It is consistent with a namespace permission boundary, but it does not prove the cause of the earlier `ERR_NVGPUCTRPERM`. No historical failure was retried and no new counter values exist. [NVIDIA counter-access guidance](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

Issue [#36](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/36) remains open. The host operator must confirm the assigned namespace's counter access and the verified Nsight executable location. After that, resume the existing frozen protocol with a new qualification identity for seed 165; require both exact outputs and all four counters before any seeds 166–168. This note does not claim a resolved permission issue, measured DRAM/L2 effect or root-cause diagnosis.
