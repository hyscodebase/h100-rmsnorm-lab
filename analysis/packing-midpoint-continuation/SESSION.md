# Stop and resume this continuation

All commands below run on the Mac from this checkout. Only the final run command submits GPU work. Completed units are reused; the original coordinator remains paused.

```bash
python3 -B analysis/packing-midpoint-continuation/session.py --status
python3 -B analysis/packing-midpoint-continuation/session.py --pause
```

Pause saves the active complete unit and prevents the next submission. Once that coordinator exits cleanly, resume with:

```bash
python3 -B analysis/packing-midpoint-continuation/session.py --resume
python3 -B experiments/packing-midpoint-continuation/coordinator.py --run
```

For an immediate user stop:

```bash
python3 -B analysis/packing-midpoint-continuation/session.py --stop
```

This first blocks new submissions, then sends SIGTERM only to the exact public supervisor matching the active owned request and output path. Its closing/absence receipt is saved. An interrupted unit stays unadmitted and cannot be resumed automatically under the same output name; review and a newly registered identity are required. No broad process kill, new measurement or independent GPU-resource query is performed by these controls.

Do not run the original campaign.py --run against the continuation configuration: the reviewed continuation coordinator is the entry point that schedules only the registered seven remaining combinations. Source and work pins are checked again before each submission.
