"""Independent crossing, marginal and scale checks for RankQKVRosa."""
import copy
import unittest

import numpy as np
import torch

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import _contract
from conv_rosa_transformer.rank_layer import RankQKVRosa, _Project, _crossings
from conv_rosa_transformer.rosa_layer import NBitQKVRosa
from tests.test_perturbation import brute


def oracle(z, c, x):
    # Explicitly project both ways, sampling strictly between adjacent radii.
    out = x.new_zeros(z.size(1), x.size(1))
    for j, col in enumerate(z.T):
        for i, a in enumerate(x.T):
            radii = (col[a != 0]/a[a != 0]).abs().tolist()
            for r in radii:
                next_r = min((v for v in radii if v > r), default=r+1)
                delta = a*((r+next_r)/2.)
                contrast = (col+delta > 0).double() - (col-delta > 0).double()
                out[j, i] += c[:, j] @ contrast / contrast.abs().sum() / len(radii)
    return out


class CrossingTest(unittest.TestCase):
    def test_all_radii(self):
        gen = torch.Generator().manual_seed(285)
        for n in (0, 1, 3, 17):
            z = torch.randint(-2, 3, (n, 4), generator=gen).double()
            x = torch.randint(-3, 4, (n, 5), generator=gen).double()
            x[:, 0] = 0
            c = torch.randn(z.shape, dtype=torch.double, generator=gen)
            torch.testing.assert_close(_crossings(z, c, x), oracle(z, c, x))
        x = torch.tensor([[1., 2.], [2., 1.]], dtype=torch.double)
        result = _crossings(torch.ones_like(x), torch.eye(2).double(), x)
        torch.testing.assert_close(result, torch.tensor([[.25, .75], [.75, .25]]).double())
        with self.assertRaises(ValueError):
            _crossings(x, x, x[:1])

    def test_simultaneous_actions(self):
        from itertools import product
        # Brute-force the full signed block experiment, including a shared
        # displacement for the first two outputs and exact threshold ties.
        z = torch.tensor([[0., 0., 2.], [2., 2., 1.], [-1., -1., -1.]]).double()
        c = torch.tensor([[3., 5., 7.], [0., -1., 3.], [-1., 2., -4.]]).double()
        x = torch.tensor([[1., -1.], [1., 0.], [2., 0.]]).double()
        result = _crossings(z, c, x, column=True)
        for owners in ((0, 1, 2), (0, 0, 1)):
            for i, a in enumerate(x.T):
                radii = (z[a != 0]/a[a != 0, None]).abs().flatten().tolist()
                samples, targets = [], []
                for r in radii:
                    upper = min((v for v in radii if v > r), default=r+1)
                    for signs in product((-1., 1.), repeat=max(owners)+1):
                        delta = a[:, None]*((r+upper)/2.)*torch.tensor(signs)[list(owners)]
                        diff = (z+delta > 0).double() - (z-delta > 0).double()
                        samples.append(signs)
                        targets.append((c*diff).sum()*z.size(1)/diff.abs().sum())
                predicted = torch.tensor(samples).double() @ torch.stack([
                    result[[k for k, owner in enumerate(owners) if owner == j], i].sum()
                    for j in range(max(owners)+1)])
                residual = predicted - torch.stack(targets)
                # Normal equations of the finite least-squares problem.
                torch.testing.assert_close(torch.tensor(samples).double().T @ residual,
                                           torch.zeros(max(owners)+1).double(), atol=1e-12, rtol=0.)

    def test_shared_qk_and_input(self):
        gen = torch.Generator().manual_seed(480)
        x, w, u, b, v = [torch.randn(shape, generator=gen, dtype=torch.double, requires_grad=True)
                         for shape in ((2, 3, 4), (4, 4), (4, 4), (4,), (4,))]
        z = _Project.apply(x, w, w, u, b, b, v)
        c = [torch.randn(s.shape, generator=gen, dtype=torch.double) for s in z]
        torch.autograd.backward(z, c)
        with torch.no_grad():
            h = x.flatten(0, 1)
            affine = torch.cat((torch.cat((w, w, u)), torch.cat((b, b, v))[:, None]), 1)
            joined = torch.cat(z, -1).flatten(0, 1)/affine.norm(dim=1)
            votes = torch.cat(c, -1).flatten(0, 1)
            h = torch.cat([h, torch.ones(len(h), 1)], 1)
            a, d, f = _crossings(joined, votes, h, column=True).chunk(3)
            for expected, weight, bias in [(a+d, w, b), (f, u, v)]:
                torch.testing.assert_close(weight.grad, expected[:, :-1])
                torch.testing.assert_close(bias.grad, expected[:, -1])
            inputs = [torch.cat(a, -1).flatten(0, 1).T for a in (z, c)]
            expected = oracle(*inputs, torch.cat((w, w, u)))
            torch.testing.assert_close(x.grad, expected.reshape_as(x))

    def test_pair_marginals(self):
        rng = np.random.default_rng(603)
        for n, b in [(3, 4), (8, 2), (8, 1)]:
            z = rng.integers(-1, 2, size=(3, n, b)).astype(float)
            g = rng.integers(-3, 4, size=(n, b)).astype(float)
            e0, e1 = np.ones(b), 2.*np.ones(b)
            _, cache, _ = training_forward_numpy(
                *(s[None, None] for s in z), e0[None], e1[None], credit_order="first",
                credit_to_logit="identity")
            raw = _contract(cache, g[None, None], None, 0., symmetric=True)
            expected = np.zeros(z.size)
            for t in range(1, n):
                row = np.zeros_like(g)
                row[t] = g[t]
                d, h = brute(z > 0, row, e0, e1)
                for i, marginal in enumerate(d):
                    shifts = h[i, h[i] != 0]
                    expected[i] += marginal + (.5*shifts.mean() if shifts.size else 0.)
            expected *= np.where(z.flatten() > 0, -1., 1.)
            np.testing.assert_allclose(np.array(raw[:3]).ravel(), expected, atol=1e-12)

    def test_rescaling_and_same_hard_forward(self):
        gen = torch.Generator().manual_seed(751)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(201)
            for bias in (False, True):
                layer = RankQKVRosa(8, 4, bias=bias).double()
                reference = NBitQKVRosa(8, 4, bias=bias).double()
                reference.load_state_dict(layer.state_dict())
                scaled = copy.deepcopy(layer).eval()
                with torch.no_grad():
                    for p in (scaled.q_proj, scaled.k_proj, scaled.v_proj):
                        factor = 2.**torch.randint(-8, 9, (8,), generator=gen).double()
                        p.weight.mul_(factor[:, None])
                        if bias:
                            p.bias.mul_(factor)
                x, g = [torch.randn(2, 9, 8, generator=gen, dtype=torch.double) for _ in range(2)]
                target = reference(x).detach()
                def check(m):
                    h = x.clone().requires_grad_()
                    y = m(h)
                    torch.testing.assert_close(y, target, atol=0., rtol=0.)
                    return torch.autograd.grad(y, (h, *m.parameters()), g)
                for a, b in zip(check(layer), check(scaled)):
                    torch.testing.assert_close(a, b, atol=0., rtol=0.)
                self.assertGreater(layer.last_forward_work["backward"]["nonzero_pair_rows"], 0)

    def test_transformer(self):
        from conv_rosa_transformer.rosa_transformer import RosaTransformer
        model = RosaTransformer(16, channels=8, n_layers=1, n_bits=4, rosa_factory=RankQKVRosa)
        layer = model.blocks[0].rosa
        self.assertIs(layer.q_proj, layer.k_proj)
        model(torch.arange(12).view(2, 6)).square().mean().backward()
        self.assertTrue(torch.isfinite(layer.q_proj.weight.grad).all())
        with self.assertRaises(ValueError):
            RosaTransformer(16, n_layers=1, tau=2., rosa_factory=RankQKVRosa)

    def test_empty(self):
        model = RankQKVRosa(4, 2)
        for n in (0, 1):
            x = torch.zeros(2, n, 4, requires_grad=True)
            model(x).sum().backward()
            self.assertFalse(x.grad.any())
            self.assertFalse(model.q_proj.weight.grad.any())
        with self.assertRaises(TypeError):
            RankQKVRosa(4, 2, tau=3.)
