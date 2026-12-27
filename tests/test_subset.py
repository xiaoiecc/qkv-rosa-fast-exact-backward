"""Independent checks of the mask contraction, row law and optimizer."""
import copy
from itertools import combinations, product
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.subset import SubsetQKVRosa, SubsetStep, _scores, _move, _reach
from conv_rosa_transformer.rosa_layer import NBitQKVRosa


def enumerate_output(q, k, v, empty, amplitude):
    """Enumerate all nonempty masks and all suffixes. No Hamming formula."""
    length, b = q.shape
    factors = {}
    for t in range(1, length):
        for r in range(t):
            eq = (1+q[t]*k[r])*.5
            factors[t, r] = sum(
                sum(eq[list(mask)].prod() for mask in combinations(range(b), size))
                / math.comb(b, size) for size in range(1, b+1))/b
    result = [empty]
    for t in range(1, length):
        y, z = empty, 1.
        for r in range(t):
            for h in range(1, r+2):
                w = math.prod(factors[t-i, r-i] for i in range(h))
                y = y+w*v[r+1]*amplitude
                z = z+w
        result.append(y/z)
    return torch.stack(result)


def batch(bits=4, tied=False, bias=True, dtype=torch.float32):
    layer = SubsetQKVRosa(bits*2, bits, bias=bias).to(dtype)
    if tied:
        layer.k_proj = layer.q_proj
    return layer


def update(layer, step, x, target, multiplier=1.):
    layer.zero_grad(set_to_none=True)
    step.zero_grad()
    value = layer(x)
    ((value-target).square().mean()*multiplier).backward()
    step.step()
    return value.detach()


class SubsetTests(unittest.TestCase):
    def test_all_masks_and_lengths(self):
        rng = np.random.default_rng(402)
        for n, b in ((11, 1), (5, 2), (4, 3), (3, 5)):
            signs = rng.choice([-1., 1.], (3, n, b))
            signs[0, 1:] = signs[1, :-1]
            signs[0, 2, 0] *= -1
            emb = rng.normal(size=(2, b))
            g = rng.normal(size=(n, b))
            x = torch.tensor(signs, requires_grad=True)
            pred = enumerate_output(*x, *torch.tensor(emb))
            ref, = torch.autograd.grad(pred, x, torch.tensor(g))
            _, cache, _ = training_forward_numpy(*signs[:, None, None], *emb[:, None],
                                                   credit_order="first", credit_to_logit="identity")
            actual, _, _ = _scores(cache, g[None, None])
            np.testing.assert_allclose(actual[0, 0], ref.numpy(), atol=2e-12, rtol=2e-12)

    def test_width_and_replay_boundaries(self):
        # Scalar oracle, explicitly sum products and their single-site changes.
        rng = np.random.default_rng(921)
        for n, b in ((1, 1), (8, 8), (9, 3), (10, 17), (18, 64), (26, 2),
                     (32, 4), (33, 1), (34, 8), (64, 3), (65, 64), (66, 17)):
            signs = rng.choice([-1., 1.], (3, n, b))
            signs[0, 1:] = signs[1, :-1]
            signs[0, -1, -1] *= -1
            empty, amplitude = rng.normal(size=(2, b))
            g = rng.normal(size=(n, b))

            def moments():
                q, k, v = signs
                y = np.tile(empty, (n, 1))
                z = np.ones((n, 1))
                for t in range(1, n):
                    for r in range(t):
                        m = (q[t-r:t+1] != k[:r+1]).sum(-1)
                        w = np.cumprod(((b-m)/(b*(m+1)))[::-1]).sum()
                        y[t] += w*v[r+1]*amplitude
                        z[t] += w
                return y, z

            _, cache, _ = training_forward_numpy(*signs[:, None, None], empty[None],
                                                   amplitude[None], credit_order="first")
            actual, _, _ = _scores(cache, g[None, None])
            y, z = moments()
            for i in range(3):
                for t, j in ((0, 0), (n-1, b-1), (n//2, 0), (n//2, b-1)):
                    signs[i, t, j] *= -1
                    alt, mass = moments()
                    signs[i, t, j] *= -1
                    ref = .5*signs[i, t, j]*np.sum(g*((y-alt)-(y/z)*(z-mass))/z)
                    self.assertAlmostEqual(actual[0, 0, i, t, j], ref, places=11)

    def test_no_first_or_second_hit(self):
        # Every Q bit must change. K has the larger angular margin.
        b = 6
        layer = SubsetQKVRosa(b, b, bias=False).double()
        x = torch.eye(b, dtype=torch.float64)[:2][None]
        with torch.no_grad():
            q, k, v, o = [p.weight for p in
                          (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj)]
            q.zero_()
            q[:, 1], q[:, 2] = .1, 1.
            k.zero_()
            k[:, 0] = -1.
            v.zero_()
            v[:, 1] = 1.
            o.copy_(torch.eye(b))
        step = SubsetStep(layer)
        with patch('conv_rosa_transformer.rosa_layer._HardQKVRosaFn.apply',
                   side_effect=AssertionError("older backward called")):
            y = layer(x)
            self.assertEqual(y[0, 1].abs().sum(), 0.)
            (-y[0, 1, 0]).backward()
            self.assertTrue((q.grad[:, 1] > 0).all())
            step.step()
            self.assertTrue((q[:, 1] < 0).all())
            self.assertTrue((k[:, 0] < 0).all())
            self.assertEqual(layer(x)[0, 1, 0], 1.)

    def test_hard_forward_and_embedding_gradients(self):
        torch.manual_seed(49)
        for bits in (1, 4, 7, 64):
            layer = batch(bits, tied=True, dtype=torch.float64)
            other = NBitQKVRosa(2*bits, bits, credit_order="first").double()
            other.load_state_dict(layer.state_dict())
            x = torch.randn(2, 13, 2*bits, dtype=torch.float64, requires_grad=True)
            with torch.no_grad():
                x[:, 6:12].copy_(x[:, :6])
            a, b = layer(x), other(x.detach())
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            g = torch.randn_like(a)
            a.backward(g)
            b.backward(g)
            for name in ('emb0', 'emb1'):
                torch.testing.assert_close(getattr(layer, name).grad, getattr(other, name).grad)
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_joint_reach(self):
        # Independently integrate the two Gaussian tail probabilities over
        # exponential clocks. Use time = u**2, u = 8*t**2 with t in [0,1].
        nodes, weights = np.polynomial.legendre.leggauss(128)
        t = (nodes+1)/2
        u = 8*t**2
        for d in (2, 9, 33):
            x = torch.eye(d, dtype=torch.float64)[:1]
            a = x.new_zeros((5, d))
            a[:, 0] = x.new_tensor([0., .07, -.25, .5, 1.])
            a[:, 1] = (1-a[:, 0].square()).sqrt()
            p = _reach(x, a)
            for j, c in enumerate(a[:, 0].tolist()):
                tails = [math.erfc(abs(c)*math.sqrt(d/2)/v) for v in u]
                integral = np.dot(weights, 16*t*u*np.exp(-u*u)*tails)
                self.assertAlmostEqual(float(p[0, j]), integral**2, places=11)
            # No other event can steal or dilute the mass of a tie.
            others = a[2:].repeat(25, 1)
            for change in (-1.e-10, 0., 1.e-10):
                others[0, 0] = -.25+change
                more = _reach(x, torch.cat((a, others)))
                torch.testing.assert_close(more[:, :len(a)], p, rtol=1e-14, atol=0)
                self.assertLessEqual(abs(float(more[0, 5]-p[0, 2])),
                                     math.sqrt(8*d)*abs(change)+1.e-15)

    def test_shared_votes(self):
        # Give the hard layer a synthetic credit field. Independently
        # calculate the affine-row votes and the input adjoint, including bias.
        torch.manual_seed(43)
        layer = batch(2, dtype=torch.float64)
        x = torch.randn(1, 7, 4, dtype=torch.float64, requires_grad=True)
        roles = (layer.q_proj, layer.k_proj, layer.v_proj)
        raw = torch.randn(1, 2, 3, 7, 2, dtype=x.dtype)
        zero = np.zeros((2, 2))
        with patch('conv_rosa_transformer.subset._scores', return_value=(raw.numpy(), zero, zero)):
            layer(x).sum().backward()
        with torch.no_grad():
            h = torch.nn.functional.normalize(torch.cat((x[0], x.new_ones((7, 1))), 1))
            expected = torch.zeros_like(h)
            for j, proj in enumerate(roles):
                u = torch.nn.functional.normalize(torch.cat((proj.weight, proj.bias[:, None]), 1))
                r = torch.abs(h @ u.T)
                p = torch.exp(-math.sqrt(2*h.size(1))*r).square()
                votes = raw[0, :, j].transpose(0, 1).reshape(7, 4)*p
                rows = votes.T @ h
                torch.testing.assert_close(proj.weight.grad, rows[:, :-1])
                torch.testing.assert_close(proj.bias.grad, rows[:, -1])
                expected += votes @ u
            torch.testing.assert_close(x.grad[0], expected[:, :-1])

    def test_displacement_law(self):
        # Two times, one auxiliary word draw, and an isotropic noise draw.
        a = torch.tensor([[.6, .8]], dtype=torch.float64)
        gs = torch.tensor([[1., 2.], [3., -1.]], dtype=a.dtype)
        risks = [1., 4.]
        state = {}
        for g, risk in zip(gs, risks):
            move = _move(a, g[None], torch.tensor([[risk]]), 1, state)
        p = 1-1/math.sqrt(2)
        law = [p/(1+p), 1/(1+p)]
        mean, energy = torch.zeros_like(a), 0.
        for active, i, j in product(range(2), repeat=3):
            for signs in product((-1, 1), repeat=4):
                delta = (-gs[active]+signs[0]*gs[1-active]+signs[1]*gs[i]
                         +math.sqrt(risks[j])*torch.tensor(signs[2:], dtype=a.dtype))
                prob = law[active]/64
                mean += prob*delta
                energy += prob*float(delta.square().sum())
        center = a+mean/math.sqrt(energy)
        torch.testing.assert_close(move, center/center.norm(), atol=2e-14, rtol=2e-14)

    def test_independent_row_scales_and_loss_units(self):
        torch.manual_seed(100)
        for tied, bias in product((True, False), repeat=2):
            first = batch(tied=tied, bias=bias)
            second = copy.deepcopy(first)
            rows = tuple(dict.fromkeys((second.q_proj, second.k_proj, second.v_proj)))

            @torch.no_grad()
            def scale():
                for p in rows:
                    s = torch.exp2(torch.randint(-60, 61, (8,)).float())
                    p.weight.mul_(s[:, None])
                    if bias:
                        p.bias.mul_(s)
            scale()
            u, v = SubsetStep(first), SubsetStep(second)
            for _ in range(8):
                scale()
                x, y = torch.randn(2, 2, 19, 8)
                l, r = update(first, u, x, y), update(second, v, x, y, 128.)
                torch.testing.assert_close(l, r, rtol=0, atol=0)
                for p, q in zip(first.parameters(), second.parameters()):
                    torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_resume_and_nonbinary_scale(self):
        torch.manual_seed(726)
        m = batch(tied=True)
        opt = SubsetStep(m)
        x, y = torch.randn(2, 3, 12, 8)
        update(m, opt, x, y)
        new = batch(tied=True)
        other = SubsetStep(new)
        new.load_state_dict(m.state_dict())
        other.load_state_dict(opt.state_dict())
        for _ in range(3):
            x, y = torch.randn(2, 3, 12, 8)
            update(m, opt, x, y)
            update(new, other, x, y)
            for a, b in zip(opt.state.values(), other.state.values()):
                for name in a:
                    torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
        m = batch(dtype=torch.float64)
        new = copy.deepcopy(m)
        with torch.no_grad():
            for p in (new.q_proj, new.k_proj, new.v_proj):
                s = torch.exp(torch.randn(8, dtype=torch.float64)*3)
                p.weight.mul_(s[:, None])
                p.bias.mul_(s)
        for layer in (m, new):
            update(layer, SubsetStep(layer), x.double(), y.double())
        for a, b in zip(m.parameters(), new.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)

    def test_invalid_inputs(self):
        for width in (0, 3, 65):
            with self.assertRaises(ValueError):
                SubsetQKVRosa(8, width)
        m = batch(tied=True)
        step = SubsetStep(m)
        with self.assertRaises(ValueError):
            m(torch.zeros(2, 7, 3))
        with self.assertRaises(ValueError):
            m(torch.zeros(2, 7, 8, dtype=torch.int64))
        for _ in range(2):
            m(torch.zeros(2, 7, 8)).sum().backward()
        with self.assertRaises(RuntimeError):
            step.step()
