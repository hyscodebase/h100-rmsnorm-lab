# Automated model review: timing seed 6403

This is a narrow raw-data audit of the third complete four-arm seed, 6403. It is not human review or a study-level conclusion.

## Snapshot and audit

- Audited data/report commit: `af7c0db72bc9709c39227a8419879ee71bd28343` (full active-worktree `HEAD`). The four seed-6403 raw records and rebuilt report exports are tracked at this commit.
- `python3 experiments/wait-replay-factorial/report.py --verify` passed: `collecting`, 4 qualifications, 12/16 timing units, 3/4 complete arm sets. No audit exception or export-byte mismatch.
- The audit validated registered source and selection provenance, unit receipts, arm-matched qualification evidence from the separate seed 6400, matched timing inputs and captured-binary identities, constructor requests, numerical gates, clock-envelope scope/containment, and exported arithmetic.
- All four records identify controller `67a4f8a0fa05a1b6f03451c67e30b89bc9267831`, historical workload `86988d5a23eba930d29f92610b1b46c10fff9508`, `window_only` observation, and null burst CPU/stages. A/C requested timed nonblocking events; B/D requested timed blocking events; requests were non-interprocess. The measured units use four 60-second-minimum periods per arm. This audit uses the native-window records only; it does not combine the earlier 20-second per-burst/stage profile.

## Independent raw recomputation

For each arm/backend, I summed `cpu_envelope.thread_cpu_ns` over the two measured blocks and divided by summed actual normalized rows. Wall and event throughput are the medians of the two measured block rates. Each block’s normalized rows equal actual completed graphs × 32 pairs × 3,328 rows; graph totals equal actual burst count × 8 streams × R. R32 arms recorded 20 bursts per block; R8 blocks recorded 77–79. Block CUDA-event totals equal the sum of their constituent burst event times. Diagnostic window payloads and nested envelope checks were also covered by `report.audit()`.

| Backend | Arm A CPU ns/row | B | C | D | D/A CPU | D/A wall | D/A event | Interaction ns/row | Seed bars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Split | 114.707889 | 86.182628 | 113.976137 | 2.474701 | 0.021574 | 0.997257 | 0.997953 | −82.976176 | Pass |
| Fused | 112.422640 | 84.527455 | 112.216978 | 2.510701 | 0.022333 | 0.997355 | 0.998080 | −81.811091 | Pass |

The independent reductions match `arm-rates.csv`, `primary.csv`, and `factorial.csv` exactly except for at most `1.42e-14` in derived floating-point values. Both backends meet this seed’s prospective CPU ≤0.50 and wall/event ≥0.99 criteria. This is one seed-level result only. Seed 6404 remains incomplete (D was running at the review snapshot); the overall decision remains pending at 12/16 timings.
