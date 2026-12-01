# Live collection synchronization note

During live collection a canonical record can arrive before its accepted transport snapshot has been copied. The offline exporter detected an orphan canonical record and refused generation. Root saved interim commit `222dc8a` before that verification had passed; its derived report still represented an earlier subset. This was a publication-order error.

The following correction copied all accepted receipts/archives first, then regenerated and byte-verified the report and telemetry audit for 16 closed units. Original GPU records, source pins and the registered measurement procedure were unchanged. Intermediate commits are historical checkpoints; the completed final report identifies the scientific data snapshot. Future live staging uses the verified input inventory rather than including newly arriving unverified canonical files.
