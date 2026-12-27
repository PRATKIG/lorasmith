"""Save adapters in the file format of Hugging Face PEFT, so other tools can load them."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .layers import adapters, inject

PREFIX = "base_model.model."


def save_adapter(model: nn.Module, folder: str | Path, base_name: str = "") -> int:
    """Write the adapter and return its size in bytes."""
    found = dict(adapters(model))
    if not found:
        raise ValueError("this model has no adapters")
    folder, first = Path(folder), next(iter(found.values()))
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, layer in found.items():
        for part in ("lora_A", "lora_B"):
            tensors[f"{PREFIX}{name}.{part}.weight"] = getattr(layer, part).detach().cpu().contiguous()
    save_file(tensors, folder / "adapter_model.safetensors")
    (folder / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_name, "r": first.rank,
        "lora_alpha": first.alpha, "lora_dropout": first.dropout.p, "use_rslora": first.rslora, "bias": "none",
        "target_modules": sorted({name.rpartition(".")[2] for name in found}), "inference_mode": True}, indent=2))
    return (folder / "adapter_model.safetensors").stat().st_size


def load_adapter(model: nn.Module, folder: str | Path) -> int:
    """Add a saved adapter to a fresh model. Every tensor must find its place."""
    config = json.loads(Path(folder, "adapter_config.json").read_text())
    count = inject(model, tuple(config["target_modules"]), config["r"], config["lora_alpha"],
                   config["lora_dropout"], config.get("use_rslora", False))
    tensors = load_file(Path(folder, "adapter_model.safetensors"))
    with torch.no_grad():
        for name, layer in adapters(model):
            for part in ("lora_A", "lora_B"):
                key = f"{PREFIX}{name}.{part}.weight"
                if key not in tensors:
                    raise ValueError(f"the adapter has nothing for {name}")
                getattr(layer, part).copy_(tensors.pop(key))
    if tensors:
        raise ValueError(f"the adapter does not belong to this model: {next(iter(tensors))} has no place")
    return count
