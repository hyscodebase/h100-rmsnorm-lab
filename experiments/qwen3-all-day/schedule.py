"""Frozen workloads and seed order. The campaign stops at the clock cutoff."""

from itertools import product


def case(name, lane, requests, prompt, output, target, repeats, workload='token'):
    return dict(name=name, lane=lane, requests=requests, prompt=prompt, output=output,
                target=target, repeats=repeats, workload=workload)


PRIMARY = [
    case('eager-decode-256-p8-o32', 'eager', 256, 8, 32, 'decode', 20),
    case('graph-decode-256-p8-o32', 'graph', 256, 8, 32, 'decode', 36),
    case('eager-decode-256-p32-o96', 'eager', 256, 32, 96, 'decode', 12),
    case('graph-decode-256-p32-o96', 'graph', 256, 32, 96, 'decode', 22),
    case('eager-text-prefill-16', 'eager', 16, 128, 96, 'prefill', 28, 'dolly'),
    case('graph-text-prefill-16', 'graph', 16, 128, 96, 'prefill', 48, 'dolly'),
    case('modern-stock-256-p8-o32', 'modern', 256, 8, 32, 'stock', 64),
    case('eager-decode-320-p8-o64', 'eager', 320, 8, 64, 'decode', 16),
    case('graph-decode-320-p8-o64', 'graph', 320, 8, 64, 'decode', 27),
    case('eager-token-prefill-64', 'eager', 64, 16, 96, 'prefill', 24),
    case('graph-token-prefill-64', 'graph', 64, 16, 96, 'prefill', 42),
    case('modern-stock-text-prefill-16', 'modern', 16, 128, 96, 'stock', 56, 'dolly'),
]


EXTENDED = [
    case(f'{lane}-decode-{n}-p{length}-o{out}', lane, n, length, out, 'decode',
         14 if lane == 'eager' else 24)
    for (n, length, out), lane in product(((384, 8, 48), (512, 8, 48), (256, 16, 192),
                                            (256, 64, 48), (320, 32, 48)), ('eager', 'graph'))
] + [
    case('eager-decode-255-control', 'eager', 255, 8, 32, 'decode', 12),
    case('eager-decode-257-boundary', 'eager', 257, 8, 32, 'decode', 16),
    case('eager-text-prefill-32', 'eager', 32, 192, 64, 'prefill', 24, 'dolly'),
    case('graph-text-prefill-32', 'graph', 32, 192, 64, 'prefill', 42, 'dolly'),
    case('modern-stock-256-p32-o96', 'modern', 256, 32, 96, 'stock', 42),
    case('modern-stock-512-p8-o48', 'modern', 512, 8, 48, 'stock', 42),
]


def schedule():
    units = []
    for round_no in range(14):
        ring = PRIMARY if round_no < 2 else PRIMARY + EXTENDED
        shift = round_no % len(ring)
        for spec in ring[shift:] + ring[:shift]:
            if spec['name'].endswith('control') and round_no != 2:
                continue
            units.append(dict(seed=5100 + round_no, spec=spec))
    return units


def continuation_schedule():
    """Extra independent seeds, reached only after all original pending units."""
    ring = PRIMARY + [x for x in EXTENDED if not x['name'].endswith('control')]
    units = []
    for round_no in range(14, 36):
        shift = round_no % len(ring)
        for spec in ring[shift:] + ring[:shift]:
            units.append(dict(seed=5100 + round_no, spec=spec))
    return units
