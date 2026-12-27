"""The public imports share implementations and checkpoint keys with old code."""

import unittest

import torch

import qkv_rosa as rosa
from conv_rosa_transformer import rosa_layer, subset


class PublicAPITest(unittest.TestCase):
    def test_shared_implementations(self):
        self.assertIs(rosa.SubsetQKVRosa, subset.SubsetQKVRosa)
        self.assertIs(rosa.SubsetStep, subset.SubsetStep)
        self.assertIs(rosa.NBitQKVRosa, rosa_layer.NBitQKVRosa)
        for name in rosa.__all__:
            self.assertTrue(callable(getattr(rosa, name)))

    def test_joint_step(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = rosa.SubsetQKVRosa(16, 4)
            qkv = rosa.SubsetStep(model)
            other = torch.optim.AdamW(qkv.other_parameters(model), lr=0.003)
            x, target = torch.randn(2, 2, 16, 16)
            before = [p.detach().clone() for p in (model.q_proj.weight, model.o_proj.weight)]
            qkv.zero_grad()
            other.zero_grad(set_to_none=True)
            (model(x) - target).square().mean().backward()
            other.step()
            qkv.step()
            for old, p in zip(before, (model.q_proj.weight, model.o_proj.weight)):
                self.assertTrue(torch.isfinite(p).all())
                self.assertFalse(torch.equal(old, p))
