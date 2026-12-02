# Read-only reconciliation of the second held-out unit

The original timing-p64-s7901 SSH returned255 without a usable local archive. The coordinator refused to retry and preserved its aborted receipt, request and connection bytes. A later read-only download obtained the original already closed remote unit: status measured, supervisor returncode0, four measured periods, and record SHA256 `1cc70be5e59a2e75dd3c7e2f707e2f060f4e66229dbaf8e663b01603c3c7ae0d`.

`recover_closed_transport.py` acquired the existing shared lock, authenticated frozen source/input bytes before and after reading, required the already closed original record/transport and downloaded only regular bounded artifact files. It executes no public GPU CLI. The original failed transport remains byte-for-byte under `original-failure/`; the later download, exact command and hashes are under `recovery/` and `RECONCILIATION.json`. The accepted receipt explicitly identifies this later read-only download and preserves the original connection error.

The unchanged campaign validator admitted the recovered bytes. The auxiliary offline reporter now also audits the preserved original failure, exact read-only command and chronological reconciliation. Three CPU mutation tests check ordinary validation, a self-consistent substituted GPU command and a concealed failed receipt. These tests are additional to the earlier82 core CPU tests and three call-envelope parser tests; they are not new native or independent review proof.

The24 frozen scientific source controls, pilot, B79, timing pin, native checkout and all18 predeclared units remain unchanged. Remaining units continue after this explicit reconciliation. This is transport recovery, not a GPU rerun or outcome-based exclusion.
