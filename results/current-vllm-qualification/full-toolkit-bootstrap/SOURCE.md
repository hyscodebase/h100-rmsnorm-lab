# Official CUDA development payload assembly

The official NVIDIA HTTPS runfile was downloaded and locally hashed, then used only in its documented extraction mode. The complete runfile remains on the assigned host and is not republished here. The recorded checksum is a local byte measurement, not a claim of an NVIDIA-signed publisher checksum.

The extraction preserved the official component files. The recorded assembler merged 24 development/compiler/math-library components into a new task-local prefix, accepting only identical collisions and verifying regular-file hashes. It retained internal relative symlinks and refused links escaping that prefix. This is a documented custom development-payload layout, not a claim that the interactive NVIDIA installer ran. The driver payload was not run or copied into that prefix. The raw distribution version.json driver entry, if consulted, describes the bundle rather than the loaded host driver.

The observed NVCC is12.6.85 and cuobjdump12.6.77. Global CUDA path snapshots and loaded driver-version text are identical before/after assembly. This is environment engineering evidence; no tensor/operator fixture, extension load or performance result follows.
