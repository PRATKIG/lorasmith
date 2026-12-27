"""The training loop. Only the assistant's words count towards the loss."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

IGNORE = -100


@dataclass(frozen=True)
class Settings:
    steps: int = 100
    batch: int = 8
    accumulate: int = 1  # small batches added up before each update
    rate: float = 2e-4
    warmup: int = 10
    decay: float = 0.0
    clip: float = 1.0
    seed: int = 0


def encode_chat(tokenizer, messages: list[dict], longest: int = 512) -> tuple[list[int], list[int]]:
    """Return token ids and labels. Everything except the assistant's turns gets the label -100."""
    def text(count: int, ask: bool) -> str:
        return tokenizer.apply_chat_template(messages[:count], tokenize=False, add_generation_prompt=ask)

    ids, labels, done = [], [], ""
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        for whole, learn in ((text(i, True), False), (text(i + 1, False), True)):
            if not whole.startswith(done):
                raise ValueError("this chat template changes earlier turns, so the answers cannot be marked")
            part = tokenizer.encode(whole[len(done):], add_special_tokens=False)
            ids += part
            labels += part if learn else [IGNORE] * len(part)
            done = whole
    return ids[:longest], labels[:longest]


def collate(rows: list[tuple[list[int], list[int]]], pad: int = 0) -> dict[str, torch.Tensor]:
    width = max(len(ids) for ids, _ in rows)
    return {"input_ids": torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in rows]),
            "labels": torch.tensor([labels + [IGNORE] * (width - len(labels)) for _, labels in rows]),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in rows])}


def loss_sum(model: nn.Module, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int]:
    """Summed loss and the number of tokens in it, so batches of different sizes can be added up fairly."""
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits, targets = getattr(out, "logits", out)[:, :-1], batch["labels"][:, 1:]
    keep = targets != IGNORE
    return nn.functional.cross_entropy(logits[keep].float(), targets[keep], reduction="sum"), int(keep.sum())


@torch.no_grad()
def evaluate(model: nn.Module, rows: list, batch: int = 8, pad: int = 0) -> float:
    was_training = model.training
    model.eval()
    parts = [loss_sum(model, collate(rows[i:i + batch], pad)) for i in range(0, len(rows), batch)]
    model.train(was_training)
    return sum(float(loss) for loss, _ in parts) / max(sum(n for _, n in parts), 1)


def rate_at(step: int, settings: Settings) -> float:
    """Rise in a straight line, then fall along a cosine to a tenth."""
    if step < settings.warmup:
        return settings.rate * (step + 1) / settings.warmup
    done = (step - settings.warmup) / max(settings.steps - settings.warmup, 1)
    return settings.rate * (0.1 + 0.9 * (1 + math.cos(math.pi * done)) / 2)


def train(model: nn.Module, rows: list, settings: Settings | None = None, pad: int = 0,
          on_step: Callable[[int, float], None] = lambda step, loss: None) -> list[float]:
    """Train whatever is not frozen. Returns the loss per token at every step."""
    settings = settings or Settings()
    rows = [r for r in rows if any(label != IGNORE for label in r[1][1:])]
    if not rows:
        raise ValueError("no row has an answer to learn from")
    learn = [p for p in model.parameters() if p.requires_grad]
    if not learn:
        raise ValueError("everything is frozen. Call inject() first")
    torch.manual_seed(settings.seed)
    rng, queue, losses = random.Random(settings.seed), [], []
    optimizer = torch.optim.AdamW(learn, lr=settings.rate, weight_decay=settings.decay)
    model.train()
    for step in range(settings.steps):
        for group in optimizer.param_groups:
            group["lr"] = rate_at(step, settings)
        total, count = 0.0, 0
        for _ in range(settings.accumulate):
            while len(queue) < settings.batch:  # a new shuffled round through the data
                queue += rng.sample(rows, len(rows))
            loss, n = loss_sum(model, collate([queue.pop(0) for _ in range(settings.batch)], pad))
            loss.backward()
            total, count = total + float(loss.detach()), count + n
        for p in learn:  # divide once at the end, so every token weighs the same
            if p.grad is not None:
                p.grad /= count
        nn.utils.clip_grad_norm_(learn, settings.clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(total / count)
        on_step(step + 1, losses[-1])
    return losses
