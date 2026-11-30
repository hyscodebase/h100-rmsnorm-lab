# Closed pilot review

The seed-6600 public supervisor closed with return code 0, status `qualified`, and `gate_passed=true`. Record SHA256: `88843964beda10cb504aee2ee841e3cb715237e0a4a63f085a23ea27a3e1e634`. This pilot calibrates work; its values are not held-out throughput evidence.

Root verified every receipt-declared transport and downloaded-file SHA, byte equality between original and canonical/public record, public proof equality with actual H100 CPU preparation, all six graph topology observations (2304 kernel nodes and 2303 edges in one serial chain), and 60 successful full active-slot pre/post validations. The actual candidate cubin remains `71660e5053ce06be3ed6c3d93f709e21f20d9973f4334cbd7b12cff3cee0f2f3`. Original sources and buffers remained stable.

Four output pools allocated exactly 77,309,411,328 bytes (72 GiB). After all captures, the device reported 6,693,847,040 free bytes, above the frozen 4 GiB reserve. There was no automatic pool shrink.

All six conditions have five one-R8-burst samples. Their measured CUDA-event intervals sum to 12.015778991699218 seconds; this excludes capture, warm-up, verification and other setup. The frozen derivation gives 78 bursts per held-out period: fastest projected CUDA-event time 30.12067785644531 seconds; slowest projected wall time 31.96748897060752 seconds. A separate immutable timing pin will bind these exact medians after publication. No pilot NVML time series was collected; any point resource observation is not campaign telemetry.
