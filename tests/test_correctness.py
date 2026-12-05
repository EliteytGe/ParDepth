import importlib.util
import math
import unittest

import torch
from torch.nn import functional as F

from pardepth import ParallelDepthDecoder


CUDA_AVAILABLE = (
    torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    and importlib.util.find_spec("liger_kernel") is not None
)


def direct_reference(module, states):
    """Evaluate one position at a time using explicit attention matrices."""
    def norm(vector, scale):
        return (vector / (vector.square().mean() + module.eps).sqrt()) * scale

    def rotate(x, slot):
        exponents = -torch.arange(0, module.head_dim, 2, dtype=torch.float32) / module.head_dim
        angle = slot * (module.rope_theta ** exponents)
        a, b = x.reshape(module.heads, module.head_dim).chunk(2, -1)
        return torch.cat((a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()), -1)

    seq = []
    for batch in states:
        items = []
        for position in batch:
            q, k, v, g = [], [], [], []
            for slot, vector in enumerate(position):
                normalized = norm(vector, module.attn_norm[slot])
                qw, kw, vw, gw = module.qkvg[slot].chunk(4, 0)
                q.append(rotate(qw @ normalized, slot))
                k.append(rotate(kw @ normalized, slot))
                v.append((vw @ normalized).reshape(module.heads, module.head_dim))
                g.append((gw @ normalized).sigmoid())
            q, k, v = (torch.stack(parts, dim=1) for parts in (q, k, v))
            probability = (q @ k.transpose(-2, -1) / math.sqrt(module.head_dim)).softmax(-1)
            attended = (probability @ v).transpose(0, 1).reshape(module.depth, -1)
            residuals = [vector + module.attn_out[slot] @ (attended[slot] * g[slot])
                         for slot, vector in enumerate(position)]
            fused = module.fusion.weight @ torch.cat(residuals)
            gw, uw = module.ffn_up.weight.chunk(2, 0)
            normalized = norm(fused, module.ffn_norm)
            items.append(fused + module.ffn_down.weight @ (F.silu(gw @ normalized) * (uw @ normalized)))
        seq.append(torch.stack(items))
    return torch.stack(seq)


class CorrectnessTests(unittest.TestCase):
    def test_cpu_reference_forward_and_all_gradients(self):
        torch.manual_seed(31)
        model = ParallelDepthDecoder(width=12, depth=3, heads=2, head_dim=4, intermediate=32).double()
        with torch.no_grad():
            model.attn_norm.uniform_(0.8, 1.2)
            model.ffn_norm.uniform_(0.8, 1.2)
        inputs = torch.randn(2, 3, 3, 12, dtype=torch.float64, requires_grad=True)
        actual = model.reference(inputs)
        expected = direct_reference(model, inputs)
        upstream = torch.randn_like(actual)
        named = [("input", inputs), *model.named_parameters()]
        args = tuple(parameter for _, parameter in named)
        actual_grad = torch.autograd.grad(actual, args, upstream)
        expected_grad = torch.autograd.grad(expected, args, upstream)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
        for (name, _), got, want in zip(named, actual_grad, expected_grad, strict=True):
            with self.subTest(gradient=name):
                self.assertGreater(torch.count_nonzero(want).item(), 0)
                torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)

    def test_shape_and_feed_forward_width(self):
        model = ParallelDepthDecoder(width=13, depth=3, heads=2, head_dim=4)
        override = ParallelDepthDecoder(width=13, depth=3, heads=2, head_dim=4, intermediate=21)
        self.assertEqual(override.ffn_up.out_features, 42)
        self.assertEqual(model.reference(torch.randn(2, 5, 3, 13)).shape, (2, 5, 13))
        self.assertEqual(model.ffn_norm.shape, (13,))
        self.assertEqual(model.ffn_up.out_features, 2 * (8 * 13 // 3))
        with self.assertRaisesRegex(ValueError, "Expected"):
            model.reference(torch.randn(2, 5, 2, 13))

    @unittest.skipUnless(CUDA_AVAILABLE, "requires BF16 CUDA and Liger")
    def test_cuda_forward_and_all_gradients(self):
        for seed in (72, 73):
            torch.manual_seed(seed)
            model = ParallelDepthDecoder().cuda()
            with torch.no_grad():
                model.attn_norm.uniform_(0.8, 1.2)
                model.ffn_norm.uniform_(0.8, 1.2)
            inputs = torch.randn(2, 19, 8, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            upstream = torch.randn(2, 19, 768, device="cuda", dtype=torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                actual, expected = model(inputs), model.reference(inputs)
            named = [("input", inputs), *model.named_parameters()]
            args = tuple(parameter for _, parameter in named)
            actual_grad = torch.autograd.grad(actual, args, upstream)
            expected_grad = torch.autograd.grad(expected, args, upstream)
            self.assert_relative(actual, expected, 0.016, 0.035)
            for (name, _), got, want in zip(named, actual_grad, expected_grad, strict=True):
                with self.subTest(seed=seed, gradient=name):
                    self.assertGreater(torch.count_nonzero(want).item(), 0)
                    self.assert_relative(got, want, 0.035, 0.055)

    def assert_relative(self, actual, expected, rms, peak):
        delta = actual.float() - expected.float()
        baseline = expected.float()
        self.assertLessEqual((delta.norm() / baseline.norm().clamp_min(1e-12)).item(), rms)
        self.assertLessEqual((delta.abs().max() / baseline.abs().max().clamp_min(1e-12)).item(), peak)
