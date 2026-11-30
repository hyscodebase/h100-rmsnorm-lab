# Public evidence delivery

`PUBLIC_DELIVERY.json` is the authoritative transport inventory. All58 delivered files were verified against both their transported SHA-256 and original uncompressed size/SHA-256. Files ending in `.gz` are lossless gzip copies of the named original text. `SHA256SUMS` is the unchanged original H100 exporter inventory; binaries and the broad full ELF hex dump named there remain on H100 and are not included in this Git delivery.

The original build/installed ELF files and full677MB module hex dump remain unchanged on H100 with published byte identities. Complete ELF symbols, compiler commands, exact RMSNorm SASS/resource outputs, full-module PTX, source/dependency snapshots, actual RPATH supplement, and final build manifest are delivered. The full PTX has no exact RMSNorm entry; the target was compiled as SM90 SASS. This delivery is engineering evidence and contains no performance result.

An earlier80MB transport timed out. Its partial files were preserved privately and were never accepted as complete evidence. The recovered selected delivery is independently verified; no partial gzip file is included.
