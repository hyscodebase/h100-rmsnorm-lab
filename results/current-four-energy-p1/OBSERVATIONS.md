# Native counter support passed; primary context admission was inconclusive

The fixed source, pilot, timing pin and original records remain unchanged. The native pilot qualified, but the first held-out unit closed `energy_inconclusive` with supervisor return code 3. The coordinator reported `next_unit_started=false`. Seeds 7302–7306 did not run.

The seed-7300 pilot passed 22 complete active-pool output validations, with both graphs containing 2,304 serial kernel nodes. Its dedicated eight-R8 support work observed field83 increasing from 721,499 to 2,211,078 mJ, with advancing timestamps. This establishes native counter support across known work; it is not an energy-saving comparison. The separate calibration samples fix B=78.

At seed 7301, pre-validation passed, but the boundary snapshot reported GPU process PID 3166878 while the worker's recorded PID was 3119167. The source's strict process check returned `external_compute_process_present`; that is the guard's classification, not proof that the row belonged to an unrelated workload. `work_performed=false`, the opening counter was not collected, and no primary replay was enqueued. Setup and validation had used the GPU; zero admitted primary work does not mean zero total GPU calls.

The pilot had independently recorded the same kind of mismatch: observer PID 3116532 versus reported GPU PID 3138181. Its process snapshots were context-only under the registered design. The held-out primary process gate was stricter and remained enforced. No PID was relabeled and no criterion was relaxed.

The device UUID, driver, source/build identity, original C ELF and qualified candidate codegen remain matched. The two native attempts retain all transport archives, compiled artifacts, source/pin identities, device-memory observations and process rows. Only one held-out unit was submitted; there are zero admitted primary periods and zero evaluable paired energy comparisons. The 1.5% energy screen and 0.995 throughput screen cannot be assessed.

Read-only environment checks found the same real `/usr/bin/nvidia-smi` ELF under the experiment environment. Local `/proc/self/status` exposed only the caller's namespace PID, and no unambiguous mapping to the recorded device PID was established. A namespace difference is plausible but remains unproven. This result supports a separate, registered CUDA-context lifecycle qualification; it does not establish a general PID translation rule or an energy conclusion.

Scientific data revision: `42b2991df51a35d7875d441eeae981f3fcf8f1f2`. Summary SHA256: `f3de2993a47e0d6dec1b88289e9603962f1f54f4de380aec3f1c2b8b87670250`. All 398 declared inputs and a fresh 427-file offline reproduction were verified. These are internal model/root checks, not human approval or a GPU replay.
