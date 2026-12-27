"""Teach a small model to turn an order into JSON, then test it on orders it has not seen.

Downloads SmolLM2-135M (270 MB) and trains on the CPU. Run it with --qlora to keep the model in 4 bits.
"""

import json
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lorasmith import Settings, encode_chat, inject, quantize_model, save_adapter, train

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
NAMES = "Ann Ben Carla David Emma Felix Grace Hugo Ines Jonas Karin Leo Mona Nils Olga Paul Rosa Simon Tara Uwe".split()
ITEMS = "green tea,black tea,mint tea,tea mug,glass kettle,travel kettle,tea towel,honey jar,sugar bowl,milk jug".split(",")
WAYS = ["{name} wants {n} x {item}.", "Please send {n} {item} to {name}.", "{n} {item} for {name}, thanks!",
        "Hi, this is {name}. I would like to order {n} {item}."]


def order(rng, names, items):
    facts = {"name": rng.choice(names), "item": rng.choice(items), "n": rng.randint(1, 20)}
    answer = json.dumps({"item": facts["item"], "count": facts["n"], "customer": facts["name"]})
    return [{"role": "user", "content": rng.choice(WAYS).format(**facts)}, {"role": "assistant", "content": answer}]


@torch.no_grad()
def score(model, tokenizer, chats):
    """How many answers are exactly right?"""
    model.eval()
    right, sample = 0, ""
    for chat in chats:
        prompt = tokenizer.apply_chat_template(chat[:1], tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        out = model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        right += text == chat[1]["content"]
        sample = sample or f"{chat[0]['content']}\n      -> {' '.join(text.split())[:90]}"
    return right, sample


torch.manual_seed(0)
rng = random.Random(0)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
training = [order(rng, NAMES[:15], ITEMS[:8]) for _ in range(400)]
unseen = [order(rng, NAMES[15:], ITEMS[8:]) for _ in range(40)]  # new names and new products

if "--qlora" in sys.argv:
    size = sum(p.numel() * 4 for p in model.parameters())
    quantize_model(model)
    small = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])
    print(f"4-bit weights: {size / 1e6:.0f} MB -> {small / 1e6:.0f} MB, with the embeddings left at 32 bits")
right, sample = score(model, tokenizer, unseen)
print(f"before: {right} of {len(unseen)} right\n      {sample}")
inject(model, ("q_proj", "v_proj"), rank=8, alpha=16)
learn = sum(p.numel() for p in model.parameters() if p.requires_grad)
started = time.time()
losses = train(model, [encode_chat(tokenizer, chat) for chat in training], Settings(steps=120, batch=8, rate=2e-3),
               tokenizer.pad_token_id)
print(f"trained {learn:,} weights for {len(losses)} steps in {time.time() - started:.0f} s, "
      f"loss {losses[0]:.2f} -> {losses[-1]:.3f}")
right, sample = score(model, tokenizer, unseen)
print(f"after:  {right} of {len(unseen)} right\n      {sample}")
print(f"adapter: {save_adapter(model, 'orders-adapter', MODEL) / 1e6:.1f} MB")
