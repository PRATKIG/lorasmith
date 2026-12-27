<p align="center"><img src="assets/logo.svg" width="88" alt="Lorasmith logo"></p>
<h1 align="center">Lorasmith</h1>
<p align="center"><b>Fine-tunes language models with LoRA and QLoRA</b></p>
<p align="center">
  <a href="https://github.com/PRATKIG/lorasmith/actions/workflows/tests.yml"><img src="https://github.com/PRATKIG/lorasmith/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
</p>

**Lorasmith is a free, open-source LoRA and QLoRA trainer written from scratch in PyTorch.** It adds small trainable matrices to a frozen language model, can pack the frozen part into 4 bits, and saves adapters in the format of Hugging Face PEFT. It is small enough to read from start to end.

## Quick answers

| Question | Answer |
|---|---|
| **What is Lorasmith?** | A free command-line tool and library that fine-tunes language models with LoRA and QLoRA |
| **Who is it for?** | People who want to fine-tune a small model on their own data, and to understand each step |
| **What do I give it?** | A Hugging Face model and a JSONL file of chats |
| **What do I get?** | An adapter of a few megabytes, or a merged model |
| **What does it need?** | Python 3.10 or newer and PyTorch. Install Transformers as well to train Hugging Face models |
| **Does it cost anything?** | No. It is open source under the MIT license |

**Jump to:** [Why it exists](#why-it-exists) · [Install](#install) · [Examples](#examples) · [How it works](#how-it-works) · [Limits](#limits) · [FAQ](#faq)

## Why it exists

Training all weights of a language model needs a lot of memory. LoRA leaves them alone and learns a thin correction beside them. QLoRA goes further and stores the frozen weights in 4 bits.

The usual libraries are excellent, but the important parts are spread over many files and compiled code. Lorasmith writes them out: where the 16 levels of a 4-bit weight come from, how a gradient passes through a compressed layer, and why the loss should only count the answer.

## Install

```bash
pip install git+https://github.com/PRATKIG/lorasmith
```

It needs Python 3.10 or newer, PyTorch, NumPy and safetensors. Add `transformers` to train models from Hugging Face.

## Examples

The files used here are in the [`examples`](examples) folder.

### Teach a small model a new skill

[`examples/orders.py`](examples/orders.py) trains SmolLM2-135M to turn an order into JSON, then tests it on names and products that were not in the training data. This is the output from GitHub's own servers, on a CPU:

```text
before: 0 of 40 right
      -> I'm glad you're enjoying the milk jug. It's a great way to start the day, and I'm happy to
trained 460,800 weights for 120 steps in 236 s, loss 1.83 -> 0.001
after:  40 of 40 right
      -> {"item": "milk jug", "count": 2, "customer": "Simon"}
adapter: 1.9 MB
```

### The same in 4 bits

With `--qlora` the frozen weights are packed before training starts.

```text
4-bit weights: 538 MB -> 168 MB, with the embeddings left at 32 bits
before: 0 of 40 right
      -> I'm so sorry to hear about Simon. I'm so sorry to hear about Simon. I'm so sorry to hear a
trained 460,800 weights for 120 steps in 331 s, loss 1.95 -> 0.001
after:  40 of 40 right
      -> {"item": "milk jug", "count": 2, "customer": "Simon"}
adapter: 1.9 MB
```

### Check it against PEFT

The test run also loads the finished adapter with Hugging Face PEFT and compares the outputs of both.

```text
largest difference to PEFT: 0.0e+00, after merging: 1.0e-04
```

### Train on your own data

One chat per line, in the usual `messages` format. [Corpuskiln](https://github.com/PRATKIG/corpuskiln) can clean it first.

```json
{"messages": [{"role": "user", "content": "2 green tea for Ann"}, {"role": "assistant", "content": "{\"item\": \"green tea\"}"}]}
```

```bash
pip install transformers
lorasmith train HuggingFaceTB/SmolLM2-135M-Instruct train.jsonl --valid valid.jsonl --qlora --steps 200 --out adapter
lorasmith merge adapter --out merged
```

### Use the layers in your own code

```python
from lorasmith import inject, merge_all, quantize_model, save_adapter

quantize_model(model)                                  # optional: 4-bit frozen weights
inject(model, ("q_proj", "v_proj"), rank=8, alpha=16)  # only the adapters can learn now
...
save_adapter(model, "adapter")
merge_all(model)                                       # back to normal layers
```

## How it works

- **LoRA:** `output = base(x) + B(A(x)) * alpha / rank`. B starts at zero, so training begins from the original model.
- **4-bit weights:** each block of 64 weights is scaled and rounded to 16 levels taken from the normal distribution. The scales are stored in 8 bits.
- **Training through 4 bits:** weights are unpacked when a layer needs them and thrown away again, also in the backward pass.
- **Loss:** only the assistant's words count. Everything else gets the label -100.
- **Batches:** gradients are divided by the number of answer tokens, so splitting a batch gives the same update.

## Limits

- Unpacking weights in plain PyTorch is slow. For large models use bitsandbytes with PEFT.
- It adapts linear layers only, and trains on one device.
- The order example is an easy, clearly defined task. A perfect score there says nothing about harder ones.

## FAQ

### What is the difference between LoRA and QLoRA?

Both train a small adapter next to frozen weights. QLoRA also stores those frozen weights in 4 bits, which needs far less memory.

### How much data do I need?

It depends on the task. The example here learns a fixed output format from 400 short chats. Harder tasks need more.

### Can I use the adapter with other tools?

Yes. It is saved in the PEFT format. The tests load it with PEFT and compare the outputs.

### Do I need a GPU?

Not for a small model. The example trains on a CPU in a few minutes. Larger models need a GPU.

### What do rank and alpha mean?

Rank is the thickness of the adapter: a higher rank can learn more, but takes more memory. Alpha divided by rank sets how strongly the adapter acts.

### Why does only the answer count for the loss?

Otherwise the model also learns to write questions like your users, which is not what you want from it.

## Related work

[PEFT](https://github.com/huggingface/peft) (Apache 2.0) is the standard library for adapters, with many more methods. The ideas come from the papers on [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314).

## More free tools

- [Corpuskiln](https://github.com/PRATKIG/corpuskiln) turns raw chats into a clean fine-tuning dataset
- [Servewright](https://github.com/PRATKIG/servewright) tells you which model fits your GPU and writes the server setup
- [Truthgauge](https://github.com/PRATKIG/truthgauge) tests language models for made-up answers

Found a bug or missing something? [Open an issue](https://github.com/PRATKIG/lorasmith/issues).

## About the author

Hi, I'm Prateek. I founded [SettleBuddy](https://settlebuddy.io), one AI app for your whole move to a new country. It covers visas, housing, learning the language and settling in.

Made by **Prateek Singh** ([Instagram](https://www.instagram.com/yours_trulyprateek/)), founder of **SettleBuddy** ([settlebuddy.io](https://settlebuddy.io))
