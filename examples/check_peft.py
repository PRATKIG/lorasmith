"""Load the adapter from orders.py with Hugging Face PEFT and check that both give the same numbers."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lorasmith import load_adapter, merge_all

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ids = AutoTokenizer.from_pretrained(MODEL)("Please send 3 milk jug to Tara.", return_tensors="pt")["input_ids"]


def fresh():
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()


with torch.no_grad():
    plain, ours = fresh()(ids).logits, fresh()
    load_adapter(ours, "orders-adapter")
    mine = ours(ids).logits
    peft = PeftModel.from_pretrained(fresh(), "orders-adapter").eval()(ids).logits
    merge_all(ours)
    merged = ours(ids).logits
assert (mine - plain).abs().max() > 1, "the adapter should change the output"
print(f"largest difference to PEFT: {(mine - peft).abs().max():.1e}, after merging: {(mine - merged).abs().max():.1e}")
assert torch.allclose(mine, peft, atol=1e-3) and torch.allclose(mine, merged, atol=1e-3)
