# First CUDA12.9 compiler layout check

The compiler-ID link failed after7.626seconds because the official redistribution archives place libraries under lib, while the unchanged NVCC profile searches lib64 on x86_64. cudadevrt and cudart_static were present in lib and were not found by that default search. No vLLM object probe, extension build/load or GPU operator result ran in this attempt.

The separate layout-amendment receipt adds only an internal relative lib64-to-lib alias. No vendor file, vLLM source, system CUDA link or loaded driver was patched. The next fresh configure uses the same official archive bytes plus that recorded layout alias.
