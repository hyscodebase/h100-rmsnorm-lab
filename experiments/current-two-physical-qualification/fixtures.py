"""Eight existing BF16 fixture recipes. Torch is passed only after registration gates.

The recipes follow the literal historical check.py/run.py origins pinned in
plan.json. Their previous tolerance/oracle gates are not imported or relaxed.
This qualification compares both outputs bit for bit to the current extension.
"""


def make_inputs(torch, name, rows, generator, device, width=4096):
    if width != 4096 or rows not in (256, 512, 1024, 2048):
        raise ValueError("Unsupported fixture shape")
    if name == "weight_rounding":
        x = torch.tensor([1, 1.25, 2, .75], dtype=torch.bfloat16, device=device).repeat(rows, width // 4)
        weight = x.new_tensor([.375, 1.5625, .7421875, 1.1328125]).repeat(width // 4)
        return x, torch.zeros_like(x), weight
    if name == "signed_zero":
        x = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
        x[0].fill_(-0.)
        return x, x.clone(), x.new_ones(width)
    if name in ("bf16_ties", "bf16_denominator_tie"):
        x = torch.ones((rows, width), dtype=torch.bfloat16, device=device)
        if name == "bf16_denominator_tie":
            return x, torch.full_like(x, 1 / 256), x.new_tensor([1, 2]).repeat(width // 2)
        terms = torch.tensor([1 / 256, 3 / 256, 1 / 256, 3 / 256], dtype=torch.bfloat16, device=device)
        weights = torch.tensor([1, 1.25, 1.5, 1.75], dtype=torch.bfloat16, device=device)
        return x, terms.repeat(rows, width // 4), weights.repeat(width // 4)
    if name not in ("random", "zero_rows", "cancellation", "tiny"):
        raise ValueError("Unknown qualification fixture")
    scale = 1e-5 if name == "tiny" else 1.
    x = (torch.randn((rows, width), dtype=torch.float32, generator=generator, device=device) * scale).to(torch.bfloat16)
    residual = (torch.randn((rows, width), dtype=torch.float32, generator=generator, device=device) * scale).to(torch.bfloat16)
    weight = torch.randn((width,), dtype=torch.float32, generator=generator, device=device).to(torch.bfloat16)
    if name == "zero_rows":
        x[::2].zero_()
        residual[::2].zero_()
    elif name == "cancellation":
        residual[:, ::2] = -x[:, ::2]
    return x, residual, weight
