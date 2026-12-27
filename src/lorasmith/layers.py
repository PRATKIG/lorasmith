"""LoRA: leave the big weight matrix alone and learn a small correction next to it."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch import nn

from .nf4 import NF4Linear


class LoRALinear(nn.Module):
    """output = base(x) + B(A(x)) * scale, where A and B are thin matrices.

    B starts at zero, so a new adapter changes nothing until it has learned something.
    """

    def __init__(self, base: nn.Linear | NF4Linear, rank: int = 8, alpha: float = 16, dropout: float = 0.0,
                 rslora: bool = False):
        super().__init__()
        if not 0 < rank <= min(base.in_features, base.out_features):
            raise ValueError(f"rank must be between 1 and {min(base.in_features, base.out_features)}, got {rank}")
        self.base = base.requires_grad_(False)
        device = base.codes.device if isinstance(base, NF4Linear) else base.weight.device
        self.rank, self.alpha, self.rslora = rank, alpha, rslora
        self.scale = alpha / math.sqrt(rank) if rslora else alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device))  # always 32-bit
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        small = self.dropout(x).to(self.lora_A.dtype)
        return out + (small @ self.lora_A.T @ self.lora_B.T * self.scale).to(out.dtype)

    def merged(self) -> nn.Linear:
        """A normal linear layer with the correction added in. A 4-bit base is unpacked first."""
        if isinstance(self.base, NF4Linear):
            layer = self.base.to_linear()
        else:
            layer = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None,
                              dtype=self.base.weight.dtype, device=self.base.weight.device)
            layer.load_state_dict(self.base.state_dict())
        with torch.no_grad():
            layer.weight += (self.lora_B @ self.lora_A * self.scale).to(layer.weight.dtype)
        return layer.requires_grad_(False)


def adapters(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    return ((name, layer) for name, layer in model.named_modules() if isinstance(layer, LoRALinear))


def inject(model: nn.Module, targets: tuple[str, ...] = ("q_proj", "v_proj"), rank: int = 8, alpha: float = 16,
           dropout: float = 0.0, rslora: bool = False) -> int:
    """Freeze the model and add an adapter to every linear layer with one of these names."""
    if any(True for _ in adapters(model)):
        raise ValueError("this model already has adapters")
    found = [(parent, name, child) for parent in model.modules() for name, child in parent.named_children()
             if name in targets and type(child) in (nn.Linear, NF4Linear)]
    if not found:
        names = {n.rpartition(".")[2] for n, m in model.named_modules() if type(m) in (nn.Linear, NF4Linear)}
        raise ValueError(f"no linear layer is named {' or '.join(targets)}. This model has: {', '.join(sorted(names))}")
    model.requires_grad_(False)
    for parent, name, child in found:
        setattr(parent, name, LoRALinear(child, rank, alpha, dropout, rslora))
    return len(found)


def merge_all(model: nn.Module) -> int:
    """Turn every adapter into plain weights, so the model needs no extra code to run."""
    found = [(parent, name, child) for parent in model.modules() for name, child in parent.named_children()
             if isinstance(child, LoRALinear)]
    for parent, name, child in found:
        setattr(parent, name, child.merged())
    return len(found)
