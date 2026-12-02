# Same-output three-backend RMSNorm comparison at 2048 active rows

Dataset state: complete (18 matched inputs, 108 measured periods).

Each input/pool runs the qualified C++ operator and both original Triton implementations on one shared timed output pair. The separate C++ reference pair supports exact full-output checks; a sentinel row after every output slot checks the end boundary.

## Performance decisions

The four/two and four/C++ decisions use separate denominators. A pass requires all six matched inputs to reach a 1.05 throughput ratio on both wall and CUDA-event clocks. The full-memory gate is reported separately.

### Pool 1

- Four vs two performance component: **fail**
- Four vs C++ performance component: **fail**
- Component disagreement: **False**
- Full-memory coverage complete: **False**

### Pool 64

- Four vs two performance component: **fail**
- Four vs C++ performance component: **fail**
- Component disagreement: **False**
- Full-memory coverage complete: **False**

### Pool 1152

- Four vs two performance component: **fail**
- Four vs C++ performance component: **fail**
- Component disagreement: **False**
- Full-memory coverage complete: **False**

## H100 observations

Valid one-second NVML observations: 3312 / 3312; 29 / 108 periods meet the registered full-window coverage rule; median GPU utilization 100.0%; median power 484.449 W; maximum sampled power 517.997 W; peak sampled memory 73.507 GiB.

All individual sensor reads were valid, but the registered period-edge/gap rule was complete for only 29 of 108 periods; the full-memory composite therefore remains ineligible for every pool.

These are sampled device snapshots, not energy measurement or hardware-counter evidence.

## Reproduction limits

This is a descriptive six-input study on one H100 and one pinned software/build stack. Two periods per backend are technical repeats. The results do not establish a universal row threshold, a serving default, or an isolated warp/register/cache mechanism.

Raw unit records and PTX/cubin artifacts are retained beside the summary. See `periods.csv`, `primary.csv`, `nvml_samples.csv`, `TIMING_PIN.json`, and `SOURCE_PIN.json`.
