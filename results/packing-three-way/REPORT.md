# Same-output three-backend RMSNorm comparison

Dataset state: complete (18 matched inputs, 108 measured periods).

Each input/pool runs the qualified C++ operator and both original Triton implementations on one shared timed output pair. The separate C++ reference pair supports exact full-output and tail checks.

## Performance decisions

The four/two and four/C++ decisions use separate denominators. A pass requires all six matched inputs to reach a 1.05 throughput ratio on both wall and CUDA-event clocks. The full-memory gate is reported separately.

### Pool 1

- Four vs two performance component: **pass**
- Four vs C++ performance component: **fail**
- Component disagreement: **True**
- Full-memory coverage complete: **False**

### Pool 64

- Four vs two performance component: **pass**
- Four vs C++ performance component: **fail**
- Component disagreement: **True**
- Full-memory coverage complete: **False**

### Pool 1152

- Four vs two performance component: **pass**
- Four vs C++ performance component: **fail**
- Component disagreement: **True**
- Full-memory coverage complete: **False**

## H100 observations

Valid one-second NVML observations: 3517 / 3517; median GPU utilization 99.0; median power 372.753 W; peak memory 73.432861328125 GiB.

These are sampled device snapshots, not energy measurement or hardware-counter evidence.

## Reproduction limits

This is a descriptive six-input study on one H100 and one pinned software/build stack. Two periods per backend are technical repeats. The results do not establish a universal row threshold, a serving default, or an isolated warp/register/cache mechanism.

Raw unit records and PTX/cubin artifacts are retained beside the summary. See `periods.csv`, `primary.csv`, `TIMING_PIN.json`, and `SOURCE_PIN.json`.
