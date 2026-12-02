# Seed-8500 pilot

This is the source-pinned calibration pilot for `same-output-512-three-backend-20261202`. It is a positive calibration record, not the held-out performance cohort.

- Status: `qualified`; supervisor closed with return code `0`.
- Device: NVIDIA H100 80GB HBM3 (`GPU-db5027cb-57e9-388b-012f-f4fb5cb28c2c`), driver 550.144.03.
- Design: 9 backend/pool conditions, 45 samples, 18 graph configurations, all output checks passed.
- Fixed output allocation peak: 77,342,973,952 bytes; free after capture: 6,530,269,184 bytes.
- Calibration: 384 replay bursts per timing period; projected maximum wall time per period 39.775 seconds (not the full 108-period cohort).
- Raw record SHA256: `ffdd729b226ac5981ac15c6e0c05c3ebba300101a3e718c116160e2740de73d4`.
- 12 compiled PTX/cubin/TTGIR artifacts are included and checked against the accepted record.

| Backend | Pool size | CUDA median (s) | Wall median (s) |
|---|---:|---:|---:|
| qualified_cpp | 1 | 0.078189 | 0.078813 |
| qualified_cpp | 64 | 0.090376 | 0.091016 |
| qualified_cpp | 1152 | 0.090032 | 0.090626 |
| four_physical | 1 | 0.079670 | 0.080129 |
| four_physical | 64 | 0.091946 | 0.092494 |
| four_physical | 1152 | 0.091596 | 0.092212 |
| two_physical | 1 | 0.091284 | 0.091849 |
| two_physical | 64 | 0.103024 | 0.103581 |
| two_physical | 1152 | 0.102145 | 0.102747 |

`record.json` retains the full per-sample outputs, validations, timing observations, graph geometry, capture-time pointers, allocator observations, source hashes, and codegen identities. `supervisor/` retains the raw remote record/transport and local coordinator receipt/request. `GPU_TELEMETRY.json` records the observed ordered snapshots; exact timestamps were not available for the in-run polling samples, and are left null.

The timing pin records this calibration. The pinned timing-pin command has a Git branch-list whitespace parsing issue; `supervisor/pin_timing_compat.py` applies whitespace normalization to that branch-list output and delegates the remaining checks and derivation to the unchanged pinned command.
