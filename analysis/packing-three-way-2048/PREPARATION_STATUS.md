# Preparation and execution gate status

The 2048-row plan and source pin are prepared, but the pin's publication commit is not yet bound. The runner must refuse native imports, GPU allocations, and timing until that exact pin is published and bound, the completed 512-row selection evidence is authenticated, the complete current-C parent and both positive qualification packages are verified, and host/source/build admission passes.

After merge, `register.py prepare` creates a pin over the literal controller bytes and registered evidence. Publish and bind that exact pin commit before host synchronization. The new H100 host checkout must contain the published 2048-row source; the existing C++ extension and CUDA environment are reused without permission changes.

The seed-8600 pilot must pass all nine backend/pool conditions and retain five measured R8 samples per condition. Publish its derived TIMING_PIN before timing. Held-out execution is one bounded unit at a time, with durable accepted-unit checkpoints. Uncertain or partial units are preserved and never automatically retried.

No new H100 execution or result is claimed in this source PR.
