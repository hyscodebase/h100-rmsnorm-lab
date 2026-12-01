# Closed-unit transport recovery

The original connection for timing seed7602, pool1152 returned SSH255 with an empty archive at `2026-12-01T06:53:26.483495+00:00`. The finite coordinator stopped and did not launch the next unit. This interval is not claimed as GPU activity.

The original public supervisor had already closed successfully: status measured, numerical gate passed, return code0, finished `2026-12-01T06:52:23.102263+00:00`, closed `2026-12-01T06:52:26.660168+00:00`. The unchanged remote `transport.json` also records actual CLI exit0 with no timeout. A later read-only downloader acquired the shared host lock nonblockingly, verified the original source/input maps before and after reading, and downloaded the existing record, logs and compiled artifacts. It did not run the CLI, import Torch/Triton, allocate CUDA memory or replay a graph.

All original failed local bytes are retained under `original-failure/` beside the accepted unit. `recovery/` preserves the later exact command, successful SSH status and archive. `RECONCILIATION.json` binds both byte inventories. The replacement accepted receipt describes that later download, and retains the original transport error; it does not turn the original SSH attempt into a success.

Root-agent internal review verified the unchanged campaign binding, the complete offline scientific record audit, and rejection of three modified records (unclosed supervisor, wrong seed and wrong source eligibility). This is not independent human review. Reconciliation accepted at `2026-12-01T07:17:01.742716+00:00`. Executed downloader SHA256: `5f5dfdd4ead30e1ccfa0314b742513f80a6a6cd273e66088970d6660023b57b5`.

After reconciliation, the original frozen coordinator revalidated all five accepted units and resumed at seed7602, pool1. All nine pinned scientific controllers, all qualification controllers, source kernels, public source/timing pins and measured work remain unchanged. The remaining13 units keep the original queue and original seeds; the recovered condition is not rerun.

An auxiliary offline reconciliation audit is being prepared separately. An automatic approval review rejected a combined edit-and-monitor command during active GPU collection, citing source-integrity risk. That command did not run. Further auxiliary audit edits are deferred until collection closes; a read-only check confirmed every frozen scientific source hash still matches the original binding.
