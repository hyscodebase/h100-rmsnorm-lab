# CUDA12.9 pre-registration development-prefix amendment

All24 selected component archive sizes and SHA256 values match NVIDIA's official CUDA12.9.1 redistribution manifest. The actual archive bytes remain on the assigned host; the repository preserves the measured hash records and assembly code. Component licenses/version files retain separate namespaces. No installer or driver payload executed. Global CUDA-path and loaded-driver snapshots match before/after assembly.

The initial assembly's2749 component entries are preserved unchanged. A later, separately receipted internal `lib64 -> lib` alias supplies the x86_64 library directory expected by the unpatched official nvcc.profile. Attempt5 exposed that layout requirement during compiler-ID linking; it collected no GPU/operator data. The relative task-local alias does not patch any vendor library, header or vLLM source. The full CUDA12.9 extension remains unqualified until the build and finite registered runtime gates finish.
