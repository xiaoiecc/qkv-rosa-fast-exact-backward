"""Direct oracles for the Euclidean projection rule and plane conditioning."""
import copy
import itertools
import unittest

import numpy as np
import torch

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import _contract, _rank_credit
from conv_rosa_transformer.rank_layer import RankQKVRosa, _Project, _exposures, _votes
from conv_rosa_transformer.rosa_layer import NBitQKVRosa
from tests.test_perturbation import brute


def exposure_oracle(radius):
    # Materialize the distribution for each individual crossing.
    out = torch.zeros_like(radius)
    for x, y in zip(radius, out):
        valid = torch.isfinite(x)
        for r in x[valid]:
            subset = x <= r
            y[subset] += 1./(int(subset.sum())*int(valid.sum()))
    return out


def plane_objective(z, g, amplitude):
    # Given the hidden part of the query, XOR it into each hidden key.
    # Enumerate every completion, then actually retrieve the latest match.
    q, k, v = z > 0
    n, b = q.shape
    objective = 0.
    for t in range(1, n):
        prob = 1.-(1.-2.**-b)**t
        for j in range(b):
            total = 0.
            choices = 1 << (b-1)
            for hidden in itertools.product(range(choices), repeat=t):
                for r in range(t-1, -1, -1):
                    if not hidden[r] and q[t, j] == k[r, j]:
                        total += g[t] @ ((2.*v[r+1]-1)*amplitude)
                        break
            objective += total/(b*prob*choices**t)
    return objective


class CrossingTest(unittest.TestCase):
    def test_exposures(self):
        r = torch.arange(260).double()
        # One coarse bin can contain many different radii. Verify both
        # extremes, adjacent binary64 keys, ties, and shrinking active sets.
        d = torch.stack([torch.ldexp(1.+r/1024, torch.full_like(r, -700)),
                         torch.ldexp(1.+r/1024, torch.full_like(r, 700)),
                         1.+r*2.**-52, 2.**(r % 11), r*0.])
        d[1, 3:] = torch.inf
        d[3, :100] = torch.inf
        d[4] = torch.inf
        gen = torch.Generator().manual_seed(7432)
        d = d[:, torch.randperm(d.size(1), generator=gen)]
        for a in (d, d[:, :0], d[:, :7], d.flatten()[None], d[:0]):
            torch.testing.assert_close(_exposures(a), exposure_oracle(a), rtol=1e-12, atol=1e-12)
        for invalid in (-1., float('nan')):
            with self.assertRaises(ValueError):
                _exposures(torch.tensor([[invalid]]))

    def test_plane_marginals(self):
        rng = np.random.default_rng(754)
        for n, b in ((6, 1), (5, 2), (4, 3)):
            z = rng.integers(-1, 2, size=(3, n, b)).astype(float)
            g, e1 = rng.normal(size=(n, b)), rng.normal(size=b)
            _, cache, _ = training_forward_numpy(
                *(s[None, None] for s in z), np.ones((1, b)), e1[None],
                credit_order="first", credit_to_logit="identity")
            local = _contract(cache, g[None, None], None, 0., symmetric=True)
            actual = _rank_credit(cache, g[None, None])
            expected = np.empty_like(z)
            for idx in np.ndindex(z.shape):
                plus, minus = z.copy(), z.copy()
                plus[idx], minus[idx] = 1., -1.
                expected[idx] = .5*(plane_objective(plus, g, e1)-plane_objective(minus, g, e1))
            for i in range(3):
                np.testing.assert_allclose(actual[i]-local[i], expected[i][None, None], atol=1e-12)
            for i in (3, 4):
                np.testing.assert_array_equal(actual[i], local[i])

    def test_rotation_and_zero_directions(self):
        gen = torch.Generator().manual_seed(614)
        h, w, c, a = [torch.randn(shape, generator=gen, dtype=torch.double)
                      for shape in ((10, 6), (12, 6), (10, 12), (6, 6))]
        h[0] = 0.
        w[1] = 0.
        rotation = torch.linalg.qr(a).Q
        z = h @ w.T
        dx, dw = _votes(h, w, z, c, None, True)
        dh, du = _votes(h @ rotation, w @ rotation, z, c, None, True)
        torch.testing.assert_close(dx @ rotation, dh)
        torch.testing.assert_close(dw @ rotation, du)
        a, b = _votes(h*0., w*0., z*0., c, None, True)
        self.assertFalse(a.any() or b.any())

    def test_shared_qk_and_input(self):
        gen = torch.Generator().manual_seed(480)
        x, w, u, b, v = [torch.randn(shape, generator=gen, dtype=torch.double, requires_grad=True)
                         for shape in ((2, 3, 4), (4, 4), (4, 4), (4,), (4,))]
        z = _Project.apply(x, w, w, u, b, b, v)
        c = [torch.randn(s.shape, generator=gen, dtype=torch.double) for s in z]
        torch.autograd.backward(z, c)
        with torch.no_grad():
            h, weights = x.flatten(0, 1), torch.cat((w, w, u))
            vals, votes = (torch.cat(a, -1).flatten(0, 1) for a in (z, c))
            act = torch.zeros_like(h)
            for s in range(len(h)):
                moves = -vals[s, :, None]*weights/weights.square().sum(1)[:, None]
                radii = moves.norm(dim=1)
                for radius in radii:
                    prefix = radii <= radius
                    normals = torch.nn.functional.normalize(weights[prefix])
                    act[s] += (votes[s, prefix] @ normals)/(len(weights)*int(prefix.sum()))
            torch.testing.assert_close(x.grad, act.reshape_as(x))
            h = torch.cat((h, torch.ones(len(h), 1)), 1)
            affine = torch.cat((weights, torch.cat((b, b, v))[:, None]), 1)
            # Construct each shortest displacement explicitly.
            moves = -vals[:, :, None]*h[:, None, :]/h.square().sum(1)[:, None, None]
            radii = moves.norm(dim=2)/affine.norm(dim=1)
            acc = torch.zeros_like(affine)
            for r in radii.flatten():
                prefix = radii <= r
                acc += ((votes*prefix).T @ torch.nn.functional.normalize(h))/(len(h)*int(prefix.sum()))
            a, d, f = acc.chunk(3)
            for expected, weight, bias in [(a+d, w, b), (f, u, v)]:
                torch.testing.assert_close(weight.grad, expected[:, :-1])
                torch.testing.assert_close(bias.grad, expected[:, -1])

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
