# CUDA end-event wait policy on one H100

The preceding diagnostic recorded large host/CUDA differences inside synchronization calls while the GPU work and four outputs remained identical. This experiment compares two requested flags on the timed end event. PyTorch 2.7.1 maps the blocking argument to CUDA's blocking synchronization flag. CUDA 12.8.1 documents blocking host waits for that flag and busy-waiting when it is absent. [PyTorch 2.7 event API](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Event.html) · [Versioned constructor binding](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/csrc/cuda/Event.cpp#L44-L48) · [CUDA 12.8.1 event synchronization](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-runtime-api/group__CUDART__EVENT.html)

## Registered comparison

Use one H100 with the historical BF16 projection-chain templates at revision `86988d5a23eba930d29f92610b1b46c10fff9508`. Keep 4,096 features, the original residual-kernel binaries, eight streams, 32 independent pairs per stream, both backend orders and four 24-second measured periods after their original warm-ups. The two fixed row counts are 1,536 and 3,328, both at output width 4,096.

Both policy arms use the same five-stage host instrumentation from revision `b233e92c1adfd95905c7e3cee84623ef7d4253e2`. Create the timed end event with `enable_timing=True` and requested `blocking=False` in the spin arm or `blocking=True` in the blocking arm. The begin event, completion events, stream dependencies and GPU graphs keep their original construction. The constructor request is recorded for every Replay instance. CUDA 12.8 provides no event-flag getter in the documented runtime or driver event API, so records describe the requested constructor flag.

Run fresh qualification seed 6200 for each row count and policy. Every timing unit rechecks all four outputs, immutable inputs and captured residual binaries. Use independent timing seeds 6201–6205. Each seed runs both row counts and policies. Rotate shape order across seeds and reverse policy order by seed and shape index, giving five spin-first and five blocking-first pairs across the ten shape/seed cases. The exact 24-job queue is frozen in plan.json.

## Outcomes and chosen operational criterion

For each backend in each shape/seed pair, compute measured-burst main-thread CPU seconds per normalized row as the sum of thread CPU times in the measured traces divided by the sum of normalized rows in that backend's two measured periods. Warm-up and output validation are outside this quantity. Preserve process CPU time separately.

A shape passes the chosen operational screen only if blocking uses at most 50% of the spin arm's measured-burst thread CPU per row for both backends in every one of its five complete timing seeds, while each backend's median coordinated CUDA-event throughput is at least 99% of its paired spin rate. These thresholds are chosen practical criteria. Five seeds provide a bounded robustness screen.

Publish every paired CPU/row ratio, absolute wall and CUDA-event rate, backend-order result, fused gain, wall/event difference, stage distribution, resource counter and NVML observation. Report incomplete pairs and failed gates. The requested wait policy is the changed factor, and the matched order reduces temporal confounding. Results remain scoped to these synthetic workloads, software versions and this H100. Host stages overlap device execution. Wall-minus-thread-CPU time does not identify the source of off-CPU or blocking time.

## Collection and resumption

The user authorized continued checkpoints until they request a stop. This finite study has four qualifications and twenty timing units. It has no global wall deadline. Each remote process has a 700-second limit, one shared GPU lock, a source- and mode-specific durable cache, original producing/closing receipts and bounded transport recovery.

`python3 experiments/event-wait-policy/campaign.py --pause` saves a marker. The active checkpoint finishes and the next one waits. `--resume` validates completed evidence and continues the first missing registered unit. A failed numerical or source gate stops the queue. After the twenty timing units, review the results before registering another experiment.
