# Energy-attribution evidence map

All entries are preserved observations on the pinned H100/driver/custom software lane. Completion of collection/review does not mean a hypothesis passed. The C baseline remains unchanged; energy savings remain unevaluated.

| Study | Closed observation | Claim limit |
|---|---|---|
| [Strict P1 energy](../results/current-four-energy-p1/OBSERVATIONS.md), PR95 | Native field83 pilot qualified; first7301 unit refused observer/device PID identity before primary replay | Setup/validation used72GiB CUDA; no primary energy period admitted; foreign workload not proved |
| [Strict-name lifecycle](../results/gpu-context-ownership/OBSERVATIONS.md), PR97 | First24GiB child READY; XML name empty, strict parser refused | Initialization/capture occurred; no4096-fill window or complete lifecycle |
| [Explicit empty name](../results/gpu-context-ownership-v2/OBSERVATIONS.md), PR99 | GO began24GiB work;35 valid during polls then full XML query5s timeout | Partial GPU work unknown; no complete window; timed-out partial streams not retained |
| [Direct NVML buffers](../results/gpu-context-ownership-nvml/OBSERVATIONS.md), PR101 | Two matching pre-work compute rows, zero graphics/MPS; third sampler5s timeout, no partial streams | No GO; sampler includes startup/source Git checks/NVML, so delay not localized to an API |

Each public supervisor closed its own child/process group and retained actual source/pin/runtime artifacts. Group closure is not the missing registered memory-restoration sequence. Point lists cannot prove continuous exclusivity, generic PID-namespace translation or arbitrary co-tenancy attribution.

Future sampler work needs durable per-phase monotonic receipts and GPU-free idle checks before another CUDA lifecycle design. These bounds were not silently relaxed and no old unit was relabeled. Kernel research continues through the established correctness/composite-throughput path, with the separate [two-warp exactness result](../results/current-two-physical-qualification/REPORT.md).
