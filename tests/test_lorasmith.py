import copy
import tempfile
import unittest

import torch
from torch import nn

from lorasmith import (
    LoRALinear,
    NF4Linear,
    Settings,
    adapters,
    collate,
    encode_chat,
    evaluate,
    inject,
    load_adapter,
    merge_all,
    quantize_model,
    save_adapter,
    train,
)
from lorasmith.nf4 import LEVELS, dequantize, quantize
from lorasmith.train import rate_at


class Tiny(nn.Module):
    """A one-layer language model, big enough to test everything."""

    def __init__(self, vocab=32, width=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.q_proj, self.v_proj = nn.Linear(width, width), nn.Linear(width, width, bias=False)
        self.lm_head = nn.Linear(width, vocab)

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)
        return self.lm_head(torch.tanh(self.q_proj(x)) + self.v_proj(x))


IDS = torch.arange(24).view(2, 12)


def rows(shift, n=40):
    """Sequences that count up by ``shift``."""
    return [([(s + i * shift) % 32 for i in range(12)],) * 2 for s in range(n)]


class Layers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Tiny()

    def test_new_adapter_changes_nothing_and_only_it_can_learn(self):
        before = self.model(IDS)
        self.assertEqual(inject(self.model, rank=4), 2)
        torch.testing.assert_close(self.model(IDS), before)
        learn = {n for n, p in self.model.named_parameters() if p.requires_grad}
        self.assertEqual(learn, {f"{layer}.lora_{part}" for layer in ("q_proj", "v_proj") for part in "AB"})

    def test_merge_gives_the_same_output(self):
        inject(self.model, rank=4, rslora=True)
        for _, layer in adapters(self.model):
            nn.init.normal_(layer.lora_B)
        before = self.model(IDS)
        self.assertEqual(merge_all(self.model), 2)
        torch.testing.assert_close(self.model(IDS), before, atol=1e-4, rtol=1e-4)
        self.assertIs(type(self.model.q_proj), nn.Linear)

    def test_scale(self):
        base = nn.Linear(64, 64)
        self.assertEqual(LoRALinear(base, 16, 32).scale, 2)
        self.assertEqual(LoRALinear(base, 16, 32, rslora=True).scale, 8)

    def test_mistakes(self):
        with self.assertRaisesRegex(ValueError, "This model has: lm_head, q_proj, v_proj"):
            inject(self.model, ("query",))
        with self.assertRaisesRegex(ValueError, "rank must be"):
            inject(self.model, rank=65)
        with self.assertRaisesRegex(ValueError, "frozen"):
            train(self.model.requires_grad_(False), rows(1))

    def test_save_and_load(self):
        fresh = copy.deepcopy(self.model)
        inject(self.model, rank=4, alpha=7)
        for _, layer in adapters(self.model):
            nn.init.normal_(layer.lora_B)
        with tempfile.TemporaryDirectory() as folder:
            save_adapter(self.model, folder, "tiny")
            load_adapter(fresh, folder)
            torch.testing.assert_close(fresh(IDS), self.model(IDS))
            other = Tiny()
            other.v_proj = nn.Identity()
            with self.assertRaisesRegex(ValueError, "does not belong"):
                load_adapter(other, folder)


class FourBits(unittest.TestCase):
    def test_levels_match_the_published_table(self):
        published = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                     0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]
        torch.testing.assert_close(LEVELS, torch.tensor(published), atol=1e-4, rtol=0)

    def test_error_and_size(self):
        torch.manual_seed(1)
        weight = torch.randn(300, 500) * 0.02
        packed = quantize(weight)
        back = dequantize(packed, weight.shape, torch.float32)
        self.assertLess(float((back - weight).norm() / weight.norm()), 0.1)
        bits = sum(t.numel() * t.element_size() for t in packed.values()) * 8 / weight.numel()
        self.assertLess(bits, 4.2)
        torch.testing.assert_close(dequantize(quantize(back), weight.shape, torch.float32), back, atol=2e-4, rtol=1e-2)

    def test_zeros_and_odd_shapes(self):
        for shape in ((1, 1), (3, 7), (65, 1)):
            weight = torch.zeros(shape)
            self.assertTrue(torch.equal(dequantize(quantize(weight), weight.shape, torch.float32), weight))

    def test_gradient_flows_through_a_4_bit_layer(self):
        layer = nn.Linear(64, 32)
        packed = NF4Linear(layer)
        x = torch.randn(5, 64, requires_grad=True)
        packed(x).square().sum().backward()
        y = x.detach().clone().requires_grad_()
        nn.functional.linear(y, packed.weight, packed.bias).square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)

    def test_qlora_learns_and_merges(self):
        torch.manual_seed(0)
        model = Tiny()
        self.assertEqual(quantize_model(model), 2)
        self.assertIs(type(model.lm_head), nn.Linear)
        inject(model, rank=8)
        losses = train(model, rows(3), Settings(steps=150, rate=2e-2))
        self.assertLess(losses[-1], losses[0] / 3)
        model.eval()
        before = model(IDS)
        merge_all(model)
        torch.testing.assert_close(model(IDS), before, atol=1e-3, rtol=1e-3)


class Training(unittest.TestCase):
    def test_small_batches_add_up_to_the_same_step(self):
        torch.manual_seed(0)
        one, two = Tiny(), None
        inject(one, rank=4)
        two = copy.deepcopy(one)
        data = [(ids[:4 + i % 8], labels[:4 + i % 8]) for i, (ids, labels) in enumerate(rows(1, 8))]
        train(one, data, Settings(steps=1, batch=8, warmup=1, clip=1e9))
        train(two, data, Settings(steps=1, batch=2, accumulate=4, warmup=1, clip=1e9))
        torch.testing.assert_close(one.q_proj.lora_B, two.q_proj.lora_B)

    def test_only_answers_are_learned(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "".join(f"<{m['role'][0]}>{m['content']}." for m in messages) + "<a>" * add_generation_prompt

            def encode(self, text, add_special_tokens):
                return [ord(c) for c in text]

        chat = [{"role": r, "content": c} for r, c in (("system", "S"), ("user", "hi"), ("assistant", "yo"),
                                                     ("user", "ok"), ("assistant", "bye"))]
        ids, labels = encode_chat(Tokenizer(), chat)
        self.assertEqual("".join(map(chr, ids)), "<s>S.<u>hi.<a>yo.<u>ok.<a>bye.")
        self.assertEqual("".join(chr(x) for x in labels if x != -100), "yo.bye.")

    def test_padding_does_not_change_the_loss(self):
        model = Tiny()
        short, long = rows(1)[0], rows(1)[1]
        short = (short[0][:5], short[1][:5])
        alone = (evaluate(model, [short]) * 4 + evaluate(model, [long]) * 11) / 15
        self.assertAlmostEqual(evaluate(model, [short, long]), alone, places=5)
        self.assertEqual(collate([short, long])["attention_mask"].sum().item(), 17)

    def test_learning_rate(self):
        s = Settings(steps=100, warmup=10, rate=1.0)
        self.assertAlmostEqual(rate_at(0, s), 0.1)
        self.assertAlmostEqual(rate_at(10, s), 1.0)
        self.assertAlmostEqual(rate_at(100, s), 0.1)


if __name__ == "__main__":
    unittest.main()
