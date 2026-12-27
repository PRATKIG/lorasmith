"""4-bit weights as in QLoRA: 16 levels placed where normally distributed weights are."""

from __future__ import annotations

import torch
from torch import nn

BLOCK = 64  # weights that share one scale
GROUP = 256  # scales that share one 32-bit maximum


def nf4_levels() -> torch.Tensor:
    """Evenly spaced quantiles of the normal distribution: 8 above zero, 7 below, and zero itself."""
    def quantile(p: torch.Tensor) -> torch.Tensor:
        return torch.erfinv(2 * p - 1) * 2 ** 0.5

    offset = 0.9677083
    above = quantile(torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1])
    below = -quantile(torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1])
    levels = torch.cat([above, below, torch.zeros(1, dtype=torch.float64)]).sort().values
    return (levels / levels.max()).float()


LEVELS = nf4_levels()
PAIRS = torch.stack([LEVELS.repeat_interleave(16), LEVELS.repeat(16)], 1)  # one byte holds two codes


def quantize(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pack a weight matrix into 4-bit codes. The scales are stored in 8 bits (double quantization)."""
    flat = weight.detach().float().flatten()
    blocks = nn.functional.pad(flat, (0, -len(flat) % BLOCK)).view(-1, BLOCK)
    scales = blocks.abs().amax(1)
    groups = nn.functional.pad(scales, (0, -len(scales) % GROUP)).view(-1, GROUP)
    top = groups.amax(1)
    small = (groups / top.clamp_min(1e-12)[:, None] * 255).ceil().clamp(0, 255).to(torch.uint8)
    used = (small.float() / 255 * top[:, None]).flatten()[:len(scales)]
    middle = ((LEVELS[1:] + LEVELS[:-1]) / 2).to(flat.device)  # nearest level = position between the midpoints
    codes = torch.bucketize(blocks / used.clamp_min(1e-12)[:, None], middle).to(torch.uint8).flatten()
    return {"codes": codes[::2] << 4 | codes[1::2], "scales": small.flatten()[:len(scales)], "tops": top}


def dequantize(packed: dict[str, torch.Tensor], shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
    codes, scales, tops = packed["codes"], packed["scales"], packed["tops"]
    values = PAIRS.to(codes.device)[codes.int()].view(-1, BLOCK)
    scale = scales.float() / 255 * tops.repeat_interleave(GROUP)[:len(scales)]
    return (values * scale[:, None]).flatten()[:shape.numel()].view(shape).to(dtype)


class _Apply(torch.autograd.Function):
    """Multiply by a weight that is unpacked when needed and never kept, not even for the backward pass."""

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        return nn.functional.linear(x, layer.weight, layer.bias)

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.layer.weight.to(grad.dtype), None


class NF4Linear(nn.Module):
    """A frozen linear layer that takes about an eighth of the memory of 32-bit weights."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.shape, self.dtype = base.weight.shape, base.weight.dtype
        for name, tensor in quantize(base.weight).items():
            self.register_buffer(name, tensor)
        self.register_buffer("bias", None if base.bias is None else base.bias.detach().clone())

    @property
    def weight(self) -> torch.Tensor:
        return dequantize({"codes": self.codes, "scales": self.scales, "tops": self.tops}, self.shape, self.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _Apply.apply(x, self)

    def to_linear(self) -> nn.Linear:
        layer = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, dtype=self.dtype,
                          device=self.codes.device)
        with torch.no_grad():
            layer.weight.copy_(self.weight)
            if self.bias is not None:
                layer.bias.copy_(self.bias)
        return layer.requires_grad_(False)


def quantize_model(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> int:
    """Replace every linear layer except the skipped ones. Returns how many were replaced."""
    found = [(parent, name, child) for parent in model.modules() for name, child in parent.named_children()
             if type(child) is nn.Linear and name not in skip]
    for parent, name, child in found:
        setattr(parent, name, NF4Linear(child))
    return len(found)
