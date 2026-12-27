from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from . import Settings, __version__, encode_chat, evaluate, inject, load_adapter, merge_all, quantize_model, save_adapter
from .train import train


def open_model(name: str):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ValueError("install transformers first: pip install transformers") from None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)


def read_chats(path: str) -> list[list[dict]]:
    return [json.loads(line)["messages"] for line in Path(path).read_text().splitlines() if line.strip()]


def run_train(args) -> None:
    tokenizer, model = open_model(args.model)
    if args.qlora:
        print(f"{quantize_model(model)} layers packed into 4 bits")
    count = inject(model, tuple(args.targets.split(",")), args.rank, args.alpha, args.dropout)
    learn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{count} adapters, {learn:,} weights to learn")
    pad = tokenizer.pad_token_id or 0
    rows = [encode_chat(tokenizer, chat, args.longest) for chat in read_chats(args.data)]
    held = [encode_chat(tokenizer, chat, args.longest) for chat in read_chats(args.valid)] if args.valid else []
    if held:
        print(f"validation loss before: {evaluate(model, held, args.batch, pad):.3f}")
    settings = Settings(args.steps, args.batch, args.accumulate, args.rate)
    train(model, rows, settings, pad, lambda step, loss: step % max(args.steps // 10, 1) == 0 and print(
        f"  step {step:>4}  loss {loss:.3f}", flush=True))
    if held:
        print(f"validation loss after:  {evaluate(model, held, args.batch, pad):.3f}")
    print(f"saved {args.out}, {save_adapter(model, args.out, args.model) / 1e6:.1f} MB")


def run_merge(args) -> None:
    name = json.loads(Path(args.adapter, "adapter_config.json").read_text())["base_model_name_or_path"]
    tokenizer, model = open_model(name)
    load_adapter(model, args.adapter)
    print(f"merged {merge_all(model)} adapters into {name}")
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved {args.out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lorasmith", description="Fine-tune a language model with LoRA or QLoRA.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")
    t = commands.add_parser("train", help="train an adapter on chat data")
    t.add_argument("model", help="Hugging Face name or folder")
    t.add_argument("data", help='JSONL file, one {"messages": [...]} per line')
    t.add_argument("--valid", help="JSONL file to measure progress on")
    t.add_argument("--out", default="adapter")
    t.add_argument("--qlora", action="store_true", help="keep the frozen weights in 4 bits")
    t.add_argument("--targets", default="q_proj,v_proj", help="layers to adapt")
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--alpha", type=float, default=16)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--steps", type=int, default=100)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--accumulate", type=int, default=1)
    t.add_argument("--rate", type=float, default=2e-4)
    t.add_argument("--longest", type=int, default=512, help="cut chats after this many tokens")
    t.set_defaults(run=run_train)
    m = commands.add_parser("merge", help="add an adapter to its model for good")
    m.add_argument("adapter")
    m.add_argument("--out", default="merged")
    m.set_defaults(run=run_merge)
    args = parser.parse_args(argv)
    try:
        args.run(args)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"lorasmith: {error}", file=sys.stderr)
        return 2
