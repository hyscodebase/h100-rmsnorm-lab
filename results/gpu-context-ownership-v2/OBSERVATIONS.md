# Explicit-empty-name lifecycle diagnostic: interrupted fixed work

The registered v2 unit ran on December1,2026 at14:26:10–14:26:47 KST and closed **inconclusive rc3**. Its first24GiB child completed initialization, selected large-address canaries and graph preparation. All three pre-work singleton compute observations passed with reported PID3436654 and an explicitly empty name. The child local PID was3138752. No48/72GiB child started.

The GO command was sent and fixed work began.35 valid during-work polling observations were retained, but a subsequent full nvidia-smi XML query timed out after5s (observed query envelope5.061s). The observer killed and waited for its own child. No DONE synchronization receipt exists, so the number of completed primary fills is unknown; the report counts zero **known completed full4096-fill windows**, not zero GPU calls. This does not qualify lifecycle association.

For the38 valid active-context points (3pre+35poll), median GPU utilization was100% and median point power366.5645W; device memory peaked at27,079,737,344 bytes (25.22GiB). These are point-sample statistics with the stated subset, not interval averages or sustained-period measurements. The final unavailable XML sample retained scalar resources, including100% utilization, but no process table. Partial stdout/stderr from the timed-out query was not retained by this frozen observer; the exception, timing and scalar point are preserved. All successful XML responses remain available.

The public supervisor confirmed group_empty=true, no unreaped descendants, no unit timeout or signal, and rc3. This process-group closure is not the missing registered memory-restoration sequence. The observer never imported Torch/Triton. Original controllers, source pin, failed query and partial work remain unchanged.

Native Linux CPU45/45 passed before GPU. Mac CPU44passed/1Linux-onlyskip. Runtime/child/CLI/lock code was byte-identical to the strict-name version; handling of an explicitly empty process name was a separately registered change. No energy, throughput, physical bandwidth, generic PID translation or arbitrary co-tenancy attribution claim follows.

Next conditional method question: can the documented R550 direct NVML compute/graphics/MPS process-list APIs provide bounded inventories without repeatedly collecting the full CLI XML report? A new version must bind both failures, preserve API return/count/buffer evidence, validate ABI from primary header/docs and retain all lifecycle gates. It cannot reuse these interrupted data as a successful unit.
