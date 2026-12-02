# Preparation and execution gate status

The 2048-row plan and source pin are published and bound to the exact main commit. The runner must still refuse native imports, GPU allocations, and timing until the H100 checkout matches that commit, the completed 512-row selection evidence is authenticated, the complete current-C parent and both positive qualification packages are verified, and host/source/build admission passes.

`register.py prepare` authenticated the published parent, qualification packages, and 512-row selection evidence; `register.py bind-publication` bound the exact source-pin commit. Next, fast-forward the clean H100 checkout to the bound main commit and run host/source/build admission. The existing C++ extension and CUDA environment are reused without permission changes.

The seed-8600 pilot must pass all nine backend/pool conditions and retain five measured R8 samples per condition. Publish its derived TIMING_PIN before timing. Held-out execution is one bounded unit at a time, with durable accepted-unit checkpoints. Uncertain or partial units are preserved and never automatically retried.

No new H100 execution or result is claimed in this source PR.
