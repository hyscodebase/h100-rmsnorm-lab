# 2048-row replication session log

- User-authorized window: approximately 5 hours, beginning 2026-12-03 04:35 KST; target stop 09:35 KST. These are approximate boundaries from the active session handoff.
- Research task: independently replicate the published same-output 2048-row three-backend cohort with 18 fresh seeds; 54 matched units / 324 periods; preserve the previous cohort as selection evidence only.
- Current execution state at 2026-12-03 05:13 KST: plan, source pin and publication binding are on main; no calibration or timing unit has run. No H100 compute has been used in this window.
- Latest main: `b642e105041e8ecb695be6fc5d3c22e25e810e58`.
- Local coordinator config: `campaign-config.json`; review binding now points to PR #159 and `reviewed=true`. GPU execution still depends on the remote no-allocation admission and the positive seed-9700 pilot.

## Timeline

| KST | Event | Evidence |
| --- | --- | --- |
| ~04:35 | Started the requested five-hour continuation and selected a fresh independent 18-seed replication based on the latest completed 2048-row cohort. | Issue #155 |
| 04:49:19 | Read-only remote sample: NVIDIA H100 80GB, UUID `GPU-db5027cb-57e9-388b-012f-f4fb5cb28c2c`; 81,559 MiB total, 1 MiB used, 0% utilization, 120.99 W, 30°C. This is one point observation, not a continuous baseline or experiment sample. | `ssh traithon-h100` + `nvidia-smi --query-gpu=...`; no workload submitted |
| 04:49 | Remote H100 checkout was clean on local `main` at `582e90e`; sync to current GitHub `main` is deferred until source publication. | Read-only `git -c safe.directory=... status/log` |
| 04:51–04:53 | PR #156 automated review found two reporting defects: empty/unavailable NVML could break report generation; copied telemetry conclusion text assumed the previous cohort's result. Fixed both, retained malformed NVML evidence, and added per-pool data-derived decisions. | PR #156 comments; commits `80cc72d`, `cc4ced3` |
| 04:57 | Added coordinator `--max-units` to stop after a bounded number of newly accepted checkpoints and resume by skipping completed work. Verified CPU-only CLI help. | PR #156 commit `0b3fa56` |
| 05:01:53 | PR #156 merged to `main` after review of its latest commit found no major issues. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/156, merge `74870ad` |
| 05:03–05:05 | Fixed the dry-run output that hard-coded `registered=false`; prospective output now truthfully reports phase, study ID, registration state, and that GPU was neither queried nor executed. | PR #157 |
| 05:05:37 | PR #157 merged after review found no findings. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/157, merge `b642e10` |
| 05:06 | Regenerated registration from clean `main`; it authenticated prior selection evidence, current-C parent, both backend qualification packages, and 16 controller files. Registered design dry-run reports 54/324 and `gpu_queried=false`, `gpu_executed=false`. | `analysis/packing-three-way-2048-replication/register.py prepare`; source-pin SHA `8ddb77cdc80ccb03e87433d7a76caed6a63262426331580e293e8109ed7411ab` |
| 05:07 | Opened PR #158 to publish the source pin and registered plan. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/158 |

## Work checkpoints

1. PR #158 review and merge.
2. Bind the source-pin publication commit with `register.py bind-publication <full-commit-sha>` and publish/review that binding.
3. Set the local campaign config `reviewed=true` after the reviewed plan/source publication is on `main`; sync remote H100 checkout.
4. Run no-allocation H100 source/build admission.
5. Run the fresh seed-9700 pilot as one unit; publish/review it.
6. Derive and publish/review `TIMING_PIN.json`.
7. Run held-out timing with `--max-units 1`, preserving each accepted unit. Stop at the five-hour boundary and report the exact checkpoint if incomplete.

## Limits

The snapshot above is the only GPU resource observation during setup. Do not describe it as sustained utilization. Registered timing has not started. No test suite was run; checks so far are the CPU-only design dry run, Python AST parsing, whitespace check, and CLI help for bounded execution.
| 05:09:21 | PR #158 merged with no review findings; source pin published at `1d931813...`. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/158 |
| 05:12:56 | PR #159 merged with no review findings; plan bound to source pin publication `1d931813...`. Registered-plan dry run reports 54/324 and no GPU query/execution. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/159 |
| 05:13 | Local coordinator config was enabled against reviewed PR #159; no timing command has been issued. | `.lab/packing-three-way-2048-replication/campaign-config.json` |
| 05:13 | Enabled the local coordinator config against reviewed PR #159. Configuration validation passed; config SHA256 `ae36b94b50e9dca12f0d894899d848a0508fe4a855db470022f451a52b6e93af`. | Local-only `.lab/packing-three-way-2048-replication/campaign-config.json` |
| 05:14 | First no-allocation remote preparation stopped at Git safe-directory ownership; second stopped because the local `origin/main` ref lagged after `git pull`. Neither queried/used the GPU or acquired the experiment lock. | Remote Python exception traces; no attempt record created |
| 05:15 | Updated only the remote tracking ref `origin/main`; local H100 checkout remained clean at `25a7048`. Repeated no-allocation preparation passed with source pin, plan, selection evidence, parent and two backend qualification identities all verified; `gpu_queried=false`, `gpu_executed=false`. | Remote `preparation.prepare()` and `require_prepared()` result |
| 05:16:20 | Pre-pilot read-only sample: NVIDIA H100 80GB; 81,559 MiB total, 1 MiB used, 0% utilization, 121.82 W, 30°C. This is an instantaneous point, not an experiment period or sustained baseline. Remote checkout clean at `25a7048`. | `nvidia-smi --query-gpu=...`; `git status` |
| 05:17:24 | During pilot, read-only H100 sample: 74,982 / 81,559 MiB used (92.0%), 29% utilization, 251.23 W, 36°C. This is an instantaneous point within the running calibration; exact period telemetry will be retained separately by the experiment. | `nvidia-smi --query-gpu=...`; pilot coordinator active |
| 05:18:15 | Pilot still running with one `started` attempt and no closed canonical record. H100 sample: 74,982 / 81,559 MiB used (92.0%), 70% utilization, 285.21 W, 39°C. | Local pilot receipt + `nvidia-smi` |
| 05:18:51 | Seed-9700 pilot completed and closed `qualified` (positive numerical gate, supervisor return code 0): 9 backend/pool conditions, 5 R8 samples each (45 total), 12 compiled artifacts retained. | Local accepted record + coordinator receipt |
| 05:19 | Applying the registered pilot rule to the 45 samples selected 79 replay bursts; projected maximum wall time is 33.348 s, below the 90 s unit limit. Work count is frozen only after publication of the pilot record and timing pin. | `protocol.derive_pilot_work()` using the exact `pin_timing.py` input transformation |
| 05:19:19 | Post-pilot point sample: 1 MiB / 81,559 MiB used, 3% utilization, 123.67 W, 32°C. The 72 GiB workload allocation was released after the unit closed. | `nvidia-smi --query-gpu=...` |
| 05:21 | Published the pilot package on PR #160 for review. The PR contains 22 files including source/transport receipts and all 12 compiled artifacts; manifest integrity check passed. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/160 |
| 05:22:36 | During pilot PR review, read-only H100 point sample: 1 MiB / 81,559 MiB, 1% utilization, 121.08 W, 30°C. Device was idle between registered checkpoints. | `nvidia-smi --query-gpu=...` |
| 05:24:46 | Pilot data PR #160 merged to main as `4c375d3` after clean automated review. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/160 |
| 05:25 | Generated timing pin from that published pilot: 79 bursts, max projected wall 33.348 s. Opened PR #161; held-out timing remains stopped until review and merge. | https://github.com/hyscodebase/h100-rmsnorm-lab/pull/161; pin SHA `96fe7ed66b3c07e015580c4ff2adf0de27b2f7633e0f86d2f2bb59b8d7a7ce96` |
| 05:27:17 | While timing-pin PR review runs, the H100 remains idle: 1 MiB / 81,559 MiB, 0% utilization, 121.10 W, 30°C. | `nvidia-smi --query-gpu=...` |

| 05:29 | After timing-pin PR #161 merged, local and H100 checkouts both matched clean `main` at `ce8c035c36d95b624812b0faefe348efea292bcb`. Timing-mode no-allocation preparation passed with the registered build-proof v4 extension; `gpu_queried=false`, `gpu_executed=false`. A preliminary call using the site-packages extension was correctly rejected on the C++ ELF binding before GPU access; corrected to the reviewed extension. | local/remote git state; `preparation.prepare()` and `require_prepared()` |
| 05:33–05:37 | Ran registered held-out unit seed 9701, pool 1. Remote supervisor closed `measured`, `gate_passed=true`, return code 0, six periods, and 12 compiled artifacts. Execution SSH channel returned 255 before its archive arrived; no retry was launched. | remote `record.json` and `transport.json`; original coordinator SSH receipt |
| 05:33:32 | During the running unit, point sample: 74,708 / 81,559 MiB, 100% GPU utilization, 488.22 W, 37°C. | `nvidia-smi` |
| 05:34:43 | During the running unit, point sample: 74,708 / 81,559 MiB, 100% GPU utilization, 472.23 W, 46°C. | `nvidia-smi` |
| 05:35:17 | During the running unit, point sample: 74,708 / 81,559 MiB, 98% GPU utilization, 472.39 W, 47°C. | `nvidia-smi` |
| 05:36:06 | During the running unit, point sample: 74,708 / 81,559 MiB, 100% GPU utilization, 490.91 W, 48°C. | `nvidia-smi` |
| 05:37:24 | After the supervisor closed, point sample: 1 / 81,559 MiB, 2% utilization, 125.92 W, 35°C. | `nvidia-smi` |
| 05:40–05:43 | Re-fetched the closed remote package by successful SCP; preserved original execution SSH rc 255 separately in `execution-ssh.json` and `recovery.json`. Verified request/binding, remote transport rc 0, six closed periods, all 12 compiled-artifact hashes, then ran campaign resume validation. Accepted canonical record SHA256 `44b4937963c13542e0171a29a7bda97d8a6abca49df01d060fb3214ccfef83d4`; recovered tar SHA256 `66cc450cc816531fdb7c0d2d7b8c946371a6bc78bd1187004c9ae5dd7d1c37ee`. Recovery did not query or execute GPU work. | local recovery metadata; `campaign.validate_record()`, `campaign.read_completed()`; remote record/transport hashes |
| 05:43 | Resource roll-up for this unit: 178 valid one-second NVML samples across six periods; mean GPU utilization 99.99% (range 98–100%), sampled memory 75,271 MiB, mean power 487.2 W (range 427.8–515.4 W), max 50°C, PyTorch allocator peak 72.11 GiB. Coverage-complete flag passed for only 2/6 periods; the other four remain marked incomplete with no imputation. Current idle point sample: 1 / 81,559 MiB, 0%, 121.14 W, 30°C. | canonical raw period telemetry; remote `nvidia-smi` |

| 05:45:34–05:49:19 | Registered unit seed 9701/pool 64 completed normally: six periods, `measured`, gate passed, 12 compiled artifacts. Canonical record SHA256 `2c83dc7fbae379100e24dfd6b30fb5bfdf41717941b8e35e474174e5867781b4`. | local accepted record and coordinator receipt |
| 05:46:31 | During pool-64 run: 74,708 / 81,559 MiB used, 100% utilization, 391.07 W, 42°C. | `nvidia-smi` |
| 05:47:16 | During pool-64 run: 74,708 / 81,559 MiB used, 100% utilization, 480.04 W, 45°C. | `nvidia-smi` |
| 05:48:03 | During pool-64 run: 74,708 / 81,559 MiB used, 100% utilization, 481.56 W, 47°C. | `nvidia-smi` |
| 05:48:48 | During pool-64 run: 74,708 / 81,559 MiB used, 100% utilization, 385.71 W, 47°C. | `nvidia-smi` |
| 05:50 | Pool-64 raw resource roll-up: 188 valid 1 Hz NVML samples, mean utilization 99.98% (range 98–100%), sample memory 75,271 MiB, mean power 478.8 W (range 427.8–507.9 W), maximum 49°C, PyTorch allocator peak 72.11 GiB. Full telemetry coverage passed for 3/6 periods; three marked incomplete and unfilled. Accepted held-out tally is 2/54 units / 12/324 periods. Post-run idle sample: 1 MiB, 2%, 124.56 W, 33°C. | record-period NVML samples, resource snapshots, coordinator acceptance, `nvidia-smi` |

| 05:50:57–05:55:02 | Registered unit seed 9701/pool 1152 completed normally: six periods, `measured`, gate passed, 12 compiled artifacts. Canonical record SHA256 `02b6d34b53751452e8d10cb2c57563742299b9f50711760066500802b45f91a3`. | local accepted record and coordinator receipt |
| 05:51:36 | During pool-1152 run: 74,708 / 81,559 MiB used, 98% utilization, 462.02 W, 39°C. | `nvidia-smi` |
| 05:52:23 | During pool-1152 run: 74,708 / 81,559 MiB used, 100% utilization, 505.20 W, 47°C. | `nvidia-smi` |
| 05:53:08 | During pool-1152 run: 74,708 / 81,559 MiB used, 100% utilization, 468.45 W, 47°C. | `nvidia-smi` |
| 05:54:38 | During pool-1152 run: 74,708 / 81,559 MiB used, 100% utilization, 484.13 W, 48°C. | `nvidia-smi` |
| 05:55:27 | After unit close: 1 / 81,559 MiB, 0% utilization, 123.51 W, 36°C. | `nvidia-smi` |
| 05:55 | Pool-1152 roll-up: 188 valid 1 Hz NVML samples, mean utilization 99.99% (range 99–100%), sample memory 75,271 MiB, mean power 482.7 W (range 428.3–509.1 W), maximum 49°C, PyTorch allocator peak 72.11 GiB. Full telemetry coverage passed for 0/6 periods; all six are preserved as incomplete without imputation. Cumulative held-out tally is 3/54 units / 18/324 periods. | record-period NVML samples, resource snapshots, coordinator acceptance |

| 05:57:11–06:00:36 | Unit seed 9702/pool 1 completed normally: six periods, gate passed, 12 compiled artifacts. Canonical record SHA256 `19c1b464e2d8683bb955000d3467ca9b45c8cdd8a000aae0debe9b3bef573e93`. | accepted coordinator record |
| 06:00:39–06:04:26 | Unit seed 9702/pool 1152 completed normally: six periods, gate passed, 12 compiled artifacts. Canonical record SHA256 `3239170eec410cc1025c9a92d11f6fe7d616f3b19bb33c69f40211e8858c50e6`. | accepted coordinator record |
| 06:04:30–06:08:05 | Unit seed 9702/pool 64 completed normally: six periods, gate passed, 12 compiled artifacts. Canonical record SHA256 `4776f53f62416c56ed26e84770b8a1e6f0e5cdf119edb51b3ee02a118750d1d0`. | accepted coordinator record |
| 06:02:24 | During seed-9702/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 508.96 W, 49°C. | `nvidia-smi` |
| 06:03:17 | During seed-9702/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 470.20 W, 48°C. | `nvidia-smi` |
| 06:04:14 | During seed-9702/pool-1152: 74,708 / 81,559 MiB, 99% utilization, 485.01 W, 49°C. | `nvidia-smi` |
| 06:04:51 | During seed-9702/pool-64: 74,708 / 81,559 MiB, 98% utilization, 472.55 W, 45°C. | `nvidia-smi` |
| 06:05:31 | During seed-9702/pool-64: 74,708 / 81,559 MiB, 100% utilization, 505.79 W, 49°C. | `nvidia-smi` |
| 06:06:36 | During seed-9702/pool-64: 74,708 / 81,559 MiB, 100% utilization, 470.55 W, 48°C. | `nvidia-smi` |
| 06:07:36 | During seed-9702/pool-64: 74,708 / 81,559 MiB, 100% utilization, 484.99 W, 49°C. | `nvidia-smi` |
| 06:08:20 | After batch close: 1 / 81,559 MiB, 2%, 128.50 W, 39°C. | `nvidia-smi` |
| 06:09 | Seed 9702 across 18 periods: 553 valid 1 Hz NVML samples, mean utilization 99.99%, sampled memory 75,271 MiB, mean power 486.3 W, peak 516.0 W, max 50°C, PyTorch allocator peak 72.11 GiB. Full telemetry coverage was recorded for 1/18 periods; incomplete intervals remain marked and unfilled. Cumulative accepted held-out data: 6/54 units, 36/324 periods. | per-period telemetry roll-up and canonical records |

| 06:09–06:13:23 | Unit seed 9703/pool 64 completed normally: six periods, gate passed, 12 compiled artifacts. Canonical record SHA256 `66ed4e1ff205dc327da7298b2bee0cb6217480c1dca41b6b72027b6a85fb93d5`. | accepted coordinator record |
| 06:13:27–06:17:01 | Unit seed 9703/pool 1 completed normally: six periods, gate passed, 12 compiled artifacts. Canonical record SHA256 `3f990a6bb0f9975bd6b8e275432848866f63e8a3b85fd3dc774a4a1402a9b9dd`. | accepted coordinator record |
| 06:17:05–06:20:51 | Unit seed 9703/pool 1152 completed normally: six periods, gate passed, 12 compiled artifacts. Canonical record SHA256 `862eaa1b3cecb5bc92ebff8e247464e2d6da8d940a1e069cec7ef7c0c1250dc3`. | accepted coordinator record |
| 06:10:29 | During seed-9703/pool-64: 74,708 / 81,559 MiB, 100% utilization, 478.06 W, 44°C. | `nvidia-smi` |
| 06:11:30 | During seed-9703/pool-64: 74,708 / 81,559 MiB, 100% utilization, 508.31 W, 48°C. | `nvidia-smi` |
| 06:12:47 | During seed-9703/pool-64: 74,708 / 81,559 MiB, 100% utilization, 471.08 W, 49°C. | `nvidia-smi` |
| 06:15:09 | During seed-9703/pool-1: 74,708 / 81,559 MiB, 100% utilization, 478.92 W, 48°C. | `nvidia-smi` |
| 06:16:04 | During seed-9703/pool-1: 74,708 / 81,559 MiB, 100% utilization, 513.60 W, 50°C. | `nvidia-smi` |
| 06:17:14 | After seed-9703/pool-1 close, before next unit load: 1 / 81,559 MiB, 2%, 130.10 W, 40°C. | `nvidia-smi` |
| 06:17:54 | During seed-9703/pool-1152: 74,708 / 81,559 MiB, 63% utilization, 258.73 W, 44°C. | `nvidia-smi` |
| 06:18:45 | During seed-9703/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 481.70 W, 48°C. | `nvidia-smi` |
| 06:19:48 | During seed-9703/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 502.45 W, 48°C. | `nvidia-smi` |
| 06:21:25 | Post-batch idle sample: 1 / 81,559 MiB, 0%, 125.68 W, 35°C. | `nvidia-smi` |
| 06:21 | Seed 9703 roll-up across 18 periods: 553 valid one-second NVML samples, mean GPU utilization 99.98%, sample memory 75,271 MiB, mean power 486.7 W, peak 517.0 W, max 51°C, PyTorch allocator peak 72.11 GiB. Coverage complete for 6/18 periods; no imputation. Cumulative accepted held-out data: 9/54 units, 54/324 periods. | canonical per-period telemetry and records |

| 06:22–06:45 | Seed 9704 and 9705 batch completed: all six registered units measured, gate passed, 6 periods each, 12 compiled artifacts each. | local accepted records and coordinator receipts |
| unit complete | `timing-p1-s9704`: 6 periods; 179 valid NVML samples; coverage 1/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 489.9/516.0 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `3dcb14945bd7279937b23072d5168dab12693289a8c750e0fa472dd72fc78275`. | canonical per-unit record |
| unit complete | `timing-p64-s9704`: 6 periods; 189 valid NVML samples; coverage 3/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 481.7/510.5 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `b65bd5687c4a5b0e675e270002cdb0fec0b3669f44cc6f367e9c839100a198fd`. | canonical per-unit record |
| unit complete | `timing-p1152-s9704`: 6 periods; 190 valid NVML samples; coverage 3/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 481.9/510.4 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `a8d18f7e68014a09c96e72a16b33454ce489fc26bac6f6f3ea2ec811958e5fd6`. | canonical per-unit record |
| unit complete | `timing-p1-s9705`: 6 periods; 179 valid NVML samples; coverage 3/6; utilization mean 99.98%; sampled memory max 75271 MiB; power mean/max 494.0/516.8 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `9b61772bae662413c6099cf2d8bc04b91ff482f6a9423aa1205b48b9c19e5592`. | canonical per-unit record |
| unit complete | `timing-p64-s9705`: 6 periods; 189 valid NVML samples; coverage 2/6; utilization mean 99.98%; sampled memory max 75271 MiB; power mean/max 486.0/511.6 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `63da4bb53c93f808f1124f0bf7c820bc2a71f93b00e1d55d8a08a5a688b67032`. | canonical per-unit record |
| unit complete | `timing-p1152-s9705`: 6 periods; 188 valid NVML samples; coverage 0/6; utilization mean 99.98%; sampled memory max 75271 MiB; power mean/max 484.7/510.7 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `9a7456b6bf70b6dfa7750283d6e62114293a2f20e044da76469456317e8e04d8`. | canonical per-unit record |
| 06:45 | Six-unit batch roll-up: 1114 valid 1 Hz NVML samples, coverage complete 12/36 periods, mean utilization 99.99% (range 98.0–100.0%), sampled memory max 75271 MiB, mean power 486.3 W, peak 516.8 W, maximum 50.0°C, PyTorch allocator peak 72.11 GiB. Incomplete periods remain flagged and were not imputed. Cumulative accepted held-out total is 15/54 units / 90/324 periods. | raw period telemetry and canonical records |
| 06:45:33 | Post-batch H100 point sample: 1 / 81,559 MiB, 3% utilization, 127.63 W, 37°C. | `nvidia-smi` |

| 06:46–07:09 | Seed 9706 and 9707 batch completed: all six registered units passed the measurement gate, six periods and 12 compiled artifacts per unit. | local accepted records and coordinator receipts |
| unit complete | `timing-p1-s9706`: 6 periods; 179 valid NVML samples; coverage 3/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 492.3/517.8 W; max temp 51.0°C; allocator peak 72.11 GiB; record SHA256 `4b4239f281287728387b3efda5cbac3d04a265a23f29bc5ae64eca89d5d8b588`. | canonical record |
| unit complete | `timing-p64-s9706`: 6 periods; 187 valid NVML samples; coverage 2/6; utilization mean 99.98%; sampled memory max 75271 MiB; power mean/max 480.4/510.7 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `6fd89e37b142c864c624293d8b8f773a85eeba533cee4994e8e87687af1c55fe`. | canonical record |
| unit complete | `timing-p1152-s9706`: 6 periods; 188 valid NVML samples; coverage 5/6; utilization mean 100.0%; sampled memory max 75271 MiB; power mean/max 480.7/510.3 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `d688fe7102ee723187c16c46d3f1692915078b7df47431039c3acb2233b68b55`. | canonical record |
| unit complete | `timing-p1-s9707`: 6 periods; 178 valid NVML samples; coverage 2/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 491.9/517.6 W; max temp 51.0°C; allocator peak 72.11 GiB; record SHA256 `5986773d7b539bcc401f666b1f667f40569de67cb1c42c8b13f935229da12524`. | canonical record |
| unit complete | `timing-p64-s9707`: 6 periods; 186 valid NVML samples; coverage 2/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 483.9/510.3 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `2a85334f19c7b0c6cd84ef5e04ce719bce01ce02a1d0f11607fd4776ce898999`. | canonical record |
| unit complete | `timing-p1152-s9707`: 6 periods; 187 valid NVML samples; coverage 0/6; utilization mean 99.99%; sampled memory max 75271 MiB; power mean/max 481.6/510.5 W; max temp 50.0°C; allocator peak 72.11 GiB; record SHA256 `c1c6ffdd921e96d88c729146dfc9f4c7c5c48d0e76ec5d7171a4299ae92d0ef5`. | canonical record |
| 07:09 | Six-unit roll-up: 1105 valid one-second NVML samples, full coverage 14/36 periods, utilization mean 99.99% (range 98.0–100.0%), sampled memory max 75271 MiB, power mean 485.0 W (peak 517.8 W), max temperature 51.0°C, allocator peak 72.11 GiB. Incomplete periods remain marked and unfilled. Cumulative accepted held-out tally: 21/54 units / 126/324 periods. | raw telemetry and canonical records |

| 07:10:08–07:13:41 | Unit seed 9708/pool 1 remote supervisor closed normally as `measured`, gate passed, six periods, 12 compiled artifacts. Original execution SSH returned 255, so no automatic retry occurred. Re-fetched the already-closed package via separate successful SCP, preserved original status in `execution-ssh.json` and `recovery.json`, verified exact request/binding/transport/artifact hashes, and passed full campaign resume validation. Canonical record SHA256 `239a48df7e2a767d0650fb736e75973ca386b7399d5352bdcf71df8638cbf083`. Recovery used no GPU. | remote record/transport; local recovery metadata; `campaign.validate_record()` and `campaign.read_completed()` |
| 07:11:05 | During seed-9708/pool-1 run: 74,708 / 81,559 MiB, 98% utilization, 465.01 W, 45°C. | `nvidia-smi` |
| 07:12:11 | During seed-9708/pool-1 run: 74,708 / 81,559 MiB, 100% utilization, 491.29 W, 48°C. | `nvidia-smi` |
| 07:12:59 | During seed-9708/pool-1 run: 74,708 / 81,559 MiB, 100% utilization, 477.33 W, 48°C. | `nvidia-smi` |
| 07:13:47 | After remote unit close: 1 / 81,559 MiB, 0%, 130.50 W, 42°C. | `nvidia-smi` |
| 07:14 | Recovered unit is the 22nd accepted held-out record: 22/54 units / 132/324 periods. Recovered execution SSH status 255 is explicitly retained; successful evidence re-fetch and full validation establish the record identity. | coordinator receipt, recovery metadata, canonical record |
| 07:23:48 | Started the next sequential held-out unit, seed-9708/pool-64. | local coordinator receipt |
| 07:24:33 | During seed-9708/pool-64: 74,708 / 81,559 MiB, 100% utilization, 469.73 W, 41°C. | `nvidia-smi` |
| 07:26:10 | During seed-9708/pool-64: 74,708 / 81,559 MiB, 100% utilization, 465.68 W, 46°C. | `nvidia-smi` |
| 07:27:39 | Seed-9708/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `627194507a4659e84487b39896c5d4acb6e0166a7d4e52878289e118f8095895`. | canonical record and accepted receipt |
| 07:27:48 | Between-unit sample: 1 / 81,559 MiB, 2%, 128.12 W, 39°C. | `nvidia-smi` |
| 07:28:25 | During seed-9709/pool-64: 74,708 / 81,559 MiB, 100% utilization, 482.07 W, 47°C. | `nvidia-smi` |
| 07:29:19 | During seed-9709/pool-64: 74,708 / 81,559 MiB, 100% utilization, 510.27 W, 50°C. | `nvidia-smi` |
| 07:29:55 | During seed-9709/pool-64: 74,708 / 81,559 MiB, 100% utilization, 511.27 W, 50°C. | `nvidia-smi` |
| 07:30:33 | During seed-9709/pool-64: 74,708 / 81,559 MiB, 100% utilization, 471.32 W, 49°C. | `nvidia-smi` |
| 07:31:18 | Seed-9709/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `1b1451b6f36e6e0a0fa49c6317b9f28b1f2d435ebe380ea5e09e0153c9e1370c`. | canonical record and accepted receipt |
| 07:31:44 | Transition sample: 74,486 / 81,559 MiB, 0%, 123.21 W, 35°C. | `nvidia-smi` |
| 07:32:07 | During seed-9709/pool-1: 74,708 / 81,559 MiB, 100% utilization, 480.85 W, 43°C. | `nvidia-smi` |
| 07:33:29 | During seed-9709/pool-1: 74,708 / 81,559 MiB, 99% utilization, 479.68 W, 49°C. | `nvidia-smi` |
| 07:34:37 | During seed-9709/pool-1: 74,708 / 81,559 MiB, 100% utilization, 497.08 W, 50°C. | `nvidia-smi` |
| 07:35:09 | Seed-9709/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 07:35:46 | During seed-9709/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 459.50 W, 45°C. | `nvidia-smi` |
| 07:37:01 | During seed-9709/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 482.21 W, 48°C. | `nvidia-smi` |
| 07:38:05 | During seed-9709/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 503.38 W, 48°C. | `nvidia-smi` |
| 07:39:15 | Seed-9709/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 07:39:27 | Between-unit sample: 1 / 81,559 MiB, 1%, 127.29 W, 37°C. | `nvidia-smi` |
| 07:40:48 | During seed-9710/pool-64: 74,708 / 81,559 MiB, 100% utilization, 486.63 W, 49°C. | `nvidia-smi` |
| 07:41:51 | During seed-9710/pool-64: 74,708 / 81,559 MiB, 99% utilization, 506.36 W, 49°C. | `nvidia-smi` |
| 07:43:01 | Seed-9710/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 07:43:01 | Between-unit sample: 1 / 81,559 MiB, 0%, 128.80 W, 40°C. | `nvidia-smi` |
| 07:44:16 | During seed-9710/pool-1152: 74,708 / 81,559 MiB, 98% utilization, 478.60 W, 47°C. | `nvidia-smi` |
| 07:45:33 | During seed-9710/pool-1152: 74,708 / 81,559 MiB, 60% utilization, 464.77 W, 47°C. | `nvidia-smi` |
| 07:46:46 | During seed-9710/pool-1152: 74,708 / 81,559 MiB, 35% utilization, 240.29 W, 44°C. | `nvidia-smi` |
| 07:47:00 | Seed-9710/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `801ba40a9bd9a65b50ad9d42df521babc9b4865f33359908eae1950f7c0ca5a7`. | canonical record and accepted receipt |
| 07:47:53 | Six-unit invocation complete: accepted total 29/54 units (174/324 periods); GPU transition sample 1 / 81,559 MiB, 2%, 123.18 W, 33°C. | campaign summary; `nvidia-smi` |
| 07:49:25 | During seed-9710/pool-1: 74,708 / 81,559 MiB, 100% utilization, 472.37 W, 43°C. | `nvidia-smi` |
| 07:50:17 | During seed-9710/pool-1: 74,708 / 81,559 MiB, 100% utilization, 513.68 W, 48°C. | `nvidia-smi` |
| 07:51:27 | During seed-9710/pool-1: 74,708 / 81,559 MiB, 100% utilization, 479.40 W, 49°C. | `nvidia-smi` |
| 07:52:06 | Seed-9710/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 07:52:32 | During seed-9711/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 501.90 W, 46°C. | `nvidia-smi` |
| 07:53:53 | During seed-9711/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 469.57 W, 48°C. | `nvidia-smi` |
| 07:54:59 | During seed-9711/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 485.47 W, 49°C. | `nvidia-smi` |
| 07:55:56 | Seed-9711/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 07:56:08 | Between-unit sample: 1 / 81,559 MiB, 2%, 129.10 W, 39°C. | `nvidia-smi` |
| 07:57:20 | During seed-9711/pool-1: 74,708 / 81,559 MiB, 100% utilization, 492.26 W, 48°C. | `nvidia-smi` |
| 07:58:29 | During seed-9711/pool-1: 74,708 / 81,559 MiB, 100% utilization, 512.98 W, 50°C. | `nvidia-smi` |
| 07:59:28 | Seed-9711/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 07:59:35 | Between-unit sample: 1 / 81,559 MiB, 2%, 129.21 W, 39°C. | `nvidia-smi` |
| 08:00:50 | During seed-9711/pool-64: 74,708 / 81,559 MiB, 100% utilization, 485.81 W, 48°C. | `nvidia-smi` |
| 08:01:54 | During seed-9711/pool-64: 74,708 / 81,559 MiB, 21% utilization, 205.91 W, 47°C. | `nvidia-smi` |
| 08:03:07 | During seed-9711/pool-64: 74,708 / 81,559 MiB, 44% utilization, 339.45 W, 47°C. | `nvidia-smi` |
| 08:03:09 | Seed-9711/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:04:11 | During seed-9712/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 466.76 W, 47°C. | `nvidia-smi` |
| 08:05:28 | During seed-9712/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 479.70 W, 47°C. | `nvidia-smi` |
| 08:06:32 | During seed-9712/pool-1152: 74,708 / 81,559 MiB, 64% utilization, 257.99 W, 45°C. | `nvidia-smi` |
| 08:07:08 | Seed-9712/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:07:46 | During seed-9712/pool-64: 74,708 / 81,559 MiB, 100% utilization, 497.94 W, 47°C. | `nvidia-smi` |
| 08:09:02 | During seed-9712/pool-64: 74,708 / 81,559 MiB, 100% utilization, 470.99 W, 49°C. | `nvidia-smi` |
| 08:10:05 | During seed-9712/pool-64: 74,708 / 81,559 MiB, 100% utilization, 485.39 W, 49°C. | `nvidia-smi` |
| 08:10:51 | Seed-9712/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `28b754fd5115dfdfa5b169f483bc9210c4e9a569b4b6d9f9915e13a06f69e196`. | canonical record and accepted receipt |
| 08:11:13 | Six-unit invocation complete: accepted total 35/54 units (210/324 periods); GPU transition sample 1 / 81,559 MiB, 0%, 128.14 W, 37°C. | campaign summary; `nvidia-smi` |
| 08:12:36 | During seed-9712/pool-1: 74,708 / 81,559 MiB, 100% utilization, 468.76 W, 43°C. | `nvidia-smi` |
| 08:13:44 | During seed-9712/pool-1: 74,708 / 81,559 MiB, 34% utilization, 235.42 W, 45°C. | `nvidia-smi` |
| 08:14:53 | During seed-9712/pool-1: 74,708 / 81,559 MiB, 100% utilization, 478.66 W, 49°C. | `nvidia-smi` |
| 08:15:21 | Seed-9712/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:15:58 | During seed-9713/pool-1: 74,708 / 81,559 MiB, 100% utilization, 506.61 W, 48°C. | `nvidia-smi` |
| 08:17:14 | During seed-9713/pool-1: 74,708 / 81,559 MiB, 100% utilization, 479.27 W, 48°C. | `nvidia-smi` |
| 08:18:21 | During seed-9713/pool-1: 74,708 / 81,559 MiB, 100% utilization, 513.80 W, 49°C. | `nvidia-smi` |
| 08:18:55 | Seed-9713/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:19:24 | During seed-9713/pool-64: 74,708 / 81,559 MiB, 100% utilization, 504.11 W, 46°C. | `nvidia-smi` |
| 08:20:38 | During seed-9713/pool-64: 74,708 / 81,559 MiB, 98% utilization, 485.33 W, 49°C. | `nvidia-smi` |
| 08:21:45 | During seed-9713/pool-64: 74,708 / 81,559 MiB, 99% utilization, 469.93 W, 49°C. | `nvidia-smi` |
| 08:22:35 | Seed-9713/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:22:52 | During seed-9713/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 471.30 W, 44°C. | `nvidia-smi` |
| 08:24:06 | During seed-9713/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 469.83 W, 48°C. | `nvidia-smi` |
| 08:25:13 | During seed-9713/pool-1152: 74,708 / 81,559 MiB, 55% utilization, 254.99 W, 44°C. | `nvidia-smi` |
| 08:26:20 | During seed-9713/pool-1152: 74,708 / 81,559 MiB, 51% utilization, 372.05 W, 45°C. | `nvidia-smi` |
| 08:26:28 | Seed-9713/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:27:31 | During seed-9714/pool-1: 74,708 / 81,559 MiB, 100% utilization, 479.17 W, 48°C. | `nvidia-smi` |
| 08:28:47 | During seed-9714/pool-1: 74,708 / 81,559 MiB, 99% utilization, 488.83 W, 50°C. | `nvidia-smi` |
| 08:29:56 | During seed-9714/pool-1: 74,708 / 81,559 MiB, 27% utilization, 386.89 W, 46°C. | `nvidia-smi` |
| 08:30:54 | Seed-9714/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:31:05 | During seed-9714/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 464.66 W, 47°C. | `nvidia-smi` |
| 08:32:23 | During seed-9714/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 508.36 W, 49°C. | `nvidia-smi` |
| 08:33:30 | During seed-9714/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 481.49 W, 48°C. | `nvidia-smi` |
| 08:33:57 | Seed-9714/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `5b122d933596c01279c4376bc3312b60ce04325468c296c48ef998400f272c4d`. | canonical record and accepted receipt |
| 08:34:38 | Six-unit invocation complete: accepted total 41/54 units (246/324 periods); GPU transition sample 1 / 81,559 MiB, 1%, 125.09 W, 34°C. | campaign summary; `nvidia-smi` |
| 08:35:59 | During seed-9714/pool-64: 74,708 / 81,559 MiB, 100% utilization, 499.58 W, 46°C. | `nvidia-smi` |
| 08:37:08 | During seed-9714/pool-64: 74,708 / 81,559 MiB, 100% utilization, 470.09 W, 47°C. | `nvidia-smi` |
| 08:38:16 | During seed-9714/pool-64: 74,708 / 81,559 MiB, 100% utilization, 484.89 W, 48°C. | `nvidia-smi` |
| 08:38:43 | Seed-9714/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:39:24 | During seed-9715/pool-64: 74,708 / 81,559 MiB, 100% utilization, 478.58 W, 45°C. | `nvidia-smi` |
| 08:40:42 | During seed-9715/pool-64: 74,708 / 81,559 MiB, 100% utilization, 509.90 W, 50°C. | `nvidia-smi` |
| 08:41:50 | During seed-9715/pool-64: 74,708 / 81,559 MiB, 23% utilization, 203.11 W, 45°C. | `nvidia-smi` |
| 08:42:30 | Seed-9715/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:42:57 | During seed-9715/pool-1: 74,708 / 81,559 MiB, 100% utilization, 489.33 W, 46°C. | `nvidia-smi` |
| 08:44:11 | During seed-9715/pool-1: 74,708 / 81,559 MiB, 100% utilization, 479.79 W, 49°C. | `nvidia-smi` |
| 08:45:21 | During seed-9715/pool-1: 74,708 / 81,559 MiB, 33% utilization, 163.75 W, 45°C. | `nvidia-smi` |
| 08:46:04 | Seed-9715/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:46:29 | During seed-9715/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 456.27 W, 43°C. | `nvidia-smi` |
| 08:47:51 | During seed-9715/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 485.27 W, 49°C. | `nvidia-smi` |
| 08:49:00 | During seed-9715/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 509.88 W, 50°C. | `nvidia-smi` |
| 08:50:02 | Seed-9715/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:50:08 | Between-unit sample: 1 / 81,559 MiB, 1%, 128.42 W, 39°C. | `nvidia-smi` |
| 08:51:25 | During seed-9716/pool-64: 74,708 / 81,559 MiB, 100% utilization, 483.74 W, 48°C. | `nvidia-smi` |
| 08:52:34 | During seed-9716/pool-64: 74,708 / 81,559 MiB, 100% utilization, 507.68 W, 49°C. | `nvidia-smi` |
| 08:53:41 | Between-unit sample: 74,708 / 81,559 MiB, 1%, 127.86 W, 42°C. | `nvidia-smi` |
| 08:53:48 | Seed-9716/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 08:54:21 | During seed-9716/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 464.39 W, 45°C. | `nvidia-smi` |
| 08:55:37 | During seed-9716/pool-1152: 74,708 / 81,559 MiB, 98% utilization, 507.46 W, 50°C. | `nvidia-smi` |
| 08:56:44 | During seed-9716/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 486.38 W, 49°C. | `nvidia-smi` |
| 08:57:44 | Seed-9716/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `9c5a503a339b1b5ba707d0f72880ed26089fac07dba337a8d73d5599be584e1d`. | canonical record and accepted receipt |
| 08:57:50 | Six-unit invocation complete: accepted total 47/54 units (282/324 periods); GPU transition sample 1 / 81,559 MiB, 3%, 128.66 W, 38°C. | campaign summary; `nvidia-smi` |
| 08:59:12 | During seed-9716/pool-1: 74,708 / 81,559 MiB, 100% utilization, 471.20 W, 45°C. | `nvidia-smi` |
| 09:00:21 | During seed-9716/pool-1: 74,708 / 81,559 MiB, 100% utilization, 514.52 W, 49°C. | `nvidia-smi` |
| 09:01:30 | During seed-9716/pool-1: 74,708 / 81,559 MiB, 100% utilization, 496.55 W, 50°C. | `nvidia-smi` |
| 09:01:47 | Seed-9716/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 09:02:38 | During seed-9717/pool-1152: 74,708 / 81,559 MiB, 99% utilization, 500.14 W, 44°C. | `nvidia-smi` |
| 09:03:54 | During seed-9717/pool-1152: 74,708 / 81,559 MiB, 99% utilization, 463.63 W, 47°C. | `nvidia-smi` |
| 09:05:07 | During seed-9717/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 481.78 W, 47°C. | `nvidia-smi` |
| 09:06:04 | Seed-9717/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 09:06:14 | Between-unit sample: 1 / 81,559 MiB, 2%, 129.33 W, 39°C. | `nvidia-smi` |
| 09:07:32 | During seed-9717/pool-1: 74,708 / 81,559 MiB, 100% utilization, 495.76 W, 49°C. | `nvidia-smi` |
| 09:08:39 | During seed-9717/pool-1: 74,708 / 81,559 MiB, 100% utilization, 516.34 W, 50°C. | `nvidia-smi` |
| 09:09:35 | Seed-9717/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 09:09:47 | Between-unit sample: 1 / 81,559 MiB, 0%, 124.39 W, 37°C. | `nvidia-smi` |
| 09:11:06 | During seed-9717/pool-64: 74,708 / 81,559 MiB, 98% utilization, 220.29 W, 45°C. | `nvidia-smi` |
| 09:12:13 | During seed-9717/pool-64: 74,708 / 81,559 MiB, 31% utilization, 149.66 W, 44°C. | `nvidia-smi` |
| 09:13:21 | During seed-9717/pool-64: 74,708 / 81,559 MiB, 100% utilization, 471.47 W, 49°C. | `nvidia-smi` |
| 09:13:28 | Seed-9717/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 09:14:44 | During seed-9718/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 465.61 W, 48°C. | `nvidia-smi` |
| 09:15:59 | During seed-9718/pool-1152: 74,708 / 81,559 MiB, 100% utilization, 480.31 W, 48°C. | `nvidia-smi` |
| 09:17:06 | During seed-9718/pool-1152: 74,708 / 81,559 MiB, 99% utilization, 504.50 W, 48°C. | `nvidia-smi` |
| 09:17:38 | Seed-9718/pool-1152 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 09:18:13 | During seed-9718/pool-64: 74,708 / 81,559 MiB, 98% utilization, 494.68 W, 46°C. | `nvidia-smi` |
| 09:19:30 | During seed-9718/pool-64: 74,708 / 81,559 MiB, 99% utilization, 468.60 W, 48°C. | `nvidia-smi` |
| 09:20:37 | During seed-9718/pool-64: 74,708 / 81,559 MiB, 100% utilization, 486.01 W, 49°C. | `nvidia-smi` |
| 09:21:22 | Seed-9718/pool-64 closed accepted, gate passed, 6 periods, 12 compiled artifacts. | canonical record and accepted receipt |
| 09:21:45 | Six-unit invocation complete: accepted total 53/54 units (318/324 periods); GPU transition sample 1 / 81,559 MiB, 2%, 126.90 W, 36°C. | campaign summary; `nvidia-smi` |
| 09:23:08 | During final unit seed-9718/pool-1: 74,708 / 81,559 MiB, 100% utilization, 486.42 W, 44°C. | `nvidia-smi` |
| 09:24:15 | During final unit seed-9718/pool-1: 74,708 / 81,559 MiB, 100% utilization, 514.00 W, 49°C. | `nvidia-smi` |
| 09:25:24 | During final unit seed-9718/pool-1: 74,708 / 81,559 MiB, 100% utilization, 479.79 W, 48°C. | `nvidia-smi` |
| 09:25:49 | Final registered unit seed-9718/pool-1 closed accepted, gate passed, 6 periods, 12 compiled artifacts; record SHA256 `c76b08ef946ccc5d2244301e8a2439c650c2591f7ea5692f8dcb35f42420e236`. | canonical record and accepted receipt |
| 09:26:36 | After the 54/54-unit campaign closed: 1 / 81,559 MiB, 0%, 121.87 W, 34°C. | `nvidia-smi` |
| 09:26 | Full resume validation accepted 54/54 units and 324/324 periods. All registered gates passed; 9,951 valid 1 Hz NVML samples. Full telemetry coverage met for 94/324 periods; 230 were partial or missing and were not imputed. | `campaign.read_completed()` and campaign summary aggregation |
