import importlib.util
import unittest

import torch

from pardepth import ParallelDepthDecoder


CUDA_AVAILABLE = (
    torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    and importlib.util.find_spec("liger_kernel") is not None
)


class CausalityTests(unittest.TestCase):
    def assert_token_isolation(self, evaluate, states):
        # Change one position in one batch; every other position must remain identical.
        changed = states.detach().clone()
        changed[1, 2] += 3.5 * torch.randn_like(changed[1, 2])
        actual, modified = evaluate(states), evaluate(changed)
        unaffected = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device)
        unaffected[1, 2] = False
        torch.testing.assert_close(actual[unaffected], modified[unaffected], atol=0, rtol=0)
        self.assertFalse(torch.equal(actual[~unaffected], modified[~unaffected]))

    def assert_prefix_causality(self, evaluate, states):
        split = 4
        changed = states.detach().clone()
        changed[:, split:] = 2 * torch.randn_like(changed[:, split:])
        actual, modified = evaluate(states), evaluate(changed)
        torch.testing.assert_close(actual[:, :split], modified[:, :split], atol=0, rtol=0)
        self.assertFalse(torch.equal(actual[:, split:], modified[:, split:]))
        (gradient,) = torch.autograd.grad(actual[:, :split].float().square().sum(), states)
        self.assertEqual(torch.count_nonzero(gradient[:, split:]).item(), 0)
        self.assertGreater(torch.count_nonzero(gradient[:, :split]).item(), 0)

    def test_cpu_reference_token_isolation_and_prefix_causality(self):
        torch.manual_seed(17)
        model = ParallelDepthDecoder(width=12, depth=3, heads=2, head_dim=4, intermediate=32).double()
        states = torch.randn(2, 7, 3, 12, dtype=torch.float64, requires_grad=True)
        self.assert_token_isolation(model.reference, states)
        self.assert_prefix_causality(model.reference, states)
        tokenwise = torch.cat([model.reference(states[:, i:i + 1]) for i in range(states.size(1))], dim=1)
        torch.testing.assert_close(model.reference(states), tokenwise, atol=1e-12, rtol=1e-12)

    @unittest.skipUnless(CUDA_AVAILABLE, "requires BF16 CUDA and Liger")
    def test_cuda_token_isolation_and_prefix_causality(self):
        torch.manual_seed(72)
        model = ParallelDepthDecoder().cuda()
        states = torch.randn(2, 19, 8, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        def evaluate(inputs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(inputs)

        self.assert_token_isolation(evaluate, states)
        self.assert_prefix_causality(evaluate, states)
        with torch.no_grad():
            whole = evaluate(states)
            tokenwise = torch.cat([evaluate(states[:, i:i + 1]) for i in range(states.size(1))], dim=1)
        relative_rms = ((whole.float() - tokenwise.float()).norm() / whole.float().norm()).item()
        self.assertLess(relative_rms, 0.012)
