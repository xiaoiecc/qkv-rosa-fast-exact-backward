"""Independent forward oracle for all physical single and double flips."""
import unittest

import numpy as np

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import perturbation_numpy
from conv_rosa_transformer.rosa_core import credits_numpy


def brute(bits, g, e0, e1):
    _, n, b = bits.shape
    size = bits.size
    i, j = np.triu_indices(size, 1)
    cases = 1 + size + len(i)
    worlds = np.tile(bits.reshape(1, -1).astype(np.uint8), (cases, 1))
    worlds[1 + np.arange(size), np.arange(size)] ^= 1
    rows = 1 + size + np.arange(len(i))
    worlds[rows, i] ^= 1
    worlds[rows, j] ^= 1
    q, k, v = worlds.reshape(cases, 3, n, b).transpose(1, 0, 2, 3)
    v = 2. * v - 1.
    lengths = np.zeros((cases, n), dtype=int)
    score = np.zeros(cases)
    for t in range(1, n):
        matches = (q[:, t, None] == k[:, :t]).all(-1)
        lengths[:, 1:t] = lengths[:, :t-1] + 1
        lengths[:, 0] = 1
        lengths[:, :t] *= matches
        r = t - 1 - lengths[:, :t][:, ::-1].argmax(-1)
        y = np.where(matches.any(-1)[:, None], e1 * v[np.arange(cases), r+1], e0)
        score += (g[t] * y).sum(-1)
    d = score[1:1+size] - score[0]
    h = np.zeros((size, size))
    h[i, j] = h[j, i] = score[rows] - score[0] - d[i] - d[j]
    return d, h


class PerturbationTest(unittest.TestCase):
    def test_pairs(self):
        rng = np.random.default_rng(734)
        for n, b in [(1, 3), (3, 5), (5, 3), (10, 1), (9, 2), (6, 4), (17, 1)]:
            shape = (2, 3, n, b)
            z = rng.normal(size=(3,) + shape)
            z[:2, 0, 0] = 0
            z[0, 0, 1, 1:] = z[1, 0, 1, :-1]
            z[0, 1, 2] = z[1, 1, 2]
            e0, e1 = rng.normal(size=(2, 3, b))
            g = rng.normal(size=shape)
            direction = rng.normal(size=(2, 3, 3, n, b))
            _, cache, _ = training_forward_numpy(*z, e0, e1)
            linear, product, _ = perturbation_numpy(cache, g, direction)
            first, none, _ = perturbation_numpy(cache, g)
            np.testing.assert_array_equal(first, linear)
            self.assertIsNone(none)
            for a, c in np.ndindex(shape[:2]):
                d, h = brute(z[:, a, c] > 0, g[a, c], e0[c], e1[c])
                np.testing.assert_allclose(linear[a, c].ravel(), d, atol=2e-12)
                np.testing.assert_allclose(product[a, c].ravel(), h @ direction[a, c].ravel(), atol=2e-12)

    def test_wide_and_long(self):
        rng = np.random.default_rng(540)
        for n, b in [(99, 1), (55, 3), (96, 8), (32, 19), (13, 64)]:
            z = rng.normal(size=(3, 1, 1, n, b))
            z[0, 0, 0, 1:] = z[1, 0, 0, :-1]
            z[0, 0, 0, -1, -1] *= -1
            e0, e1 = rng.normal(size=(2, 1, b))
            _, cache, _ = training_forward_numpy(*z, e0, e1)
            g = rng.normal(size=(1, 1, n, b))
            p = rng.normal(size=(1, 1, 3, n, b))
            d, hv, _ = perturbation_numpy(cache, g, p)
            for i in rng.integers(0, 3*n*b, size=24):
                q, k, v = [a[0, 0].copy() for a in (cache.q, cache.k, cache.v_bits)]
                lane, index = divmod(i, n*b)
                if lane == 2:
                    v.flat[index] ^= 1
                else:
                    (q, k)[lane][index//b] ^= np.uint64(1 << int(index % b))
                changed = np.array(credits_numpy(q, k, v, g[0, 0], e0[0], e1[0])[:3])
                row = (changed - d).ravel()
                row[i] = 0.
                np.testing.assert_allclose(hv.flat[i], row @ p.ravel(), atol=2e-10)

    def test_training_functional_and_chain(self):
        from conv_rosa_transformer.perturbation import complete_backward_numpy
        from conv_rosa_transformer.native_training import training_backward_numpy
        import torch
        from conv_rosa_transformer.rosa_layer import NBitQKVRosa

        rng = np.random.default_rng(442)
        for b, n in [(1, 9), (2, 6), (4, 5)]:
            z = rng.normal(size=(3, n, b))
            z[0, 2, 0] = 0.
            e0, e1 = np.zeros(b), np.ones(b)
            g = rng.integers(-3, 4, size=(n, b)).astype(float)
            tau = .8
            _, cache, _ = training_forward_numpy(
                *(x[None, None] for x in z), e0[None], e1[None], credit_order="first", tau=tau)
            raw = complete_backward_numpy(cache, g[None, None], trust_diagonal=0.)
            p = 1./(1. + np.exp(np.abs(z.ravel())/tau))
            weight = p * np.exp(-b*np.abs(z.ravel())/tau)
            expected = np.zeros(z.size)
            for t in range(n):
                row = np.zeros_like(g)
                row[t] = g[t]
                d, h = brute(z > 0, row, e0, e1)
                expected += d + (h @ weight)/(1. + (h != 0.) @ weight)
            expected *= np.where(z.ravel() > 0, -1., 1.)*p*(1-p)/tau
            np.testing.assert_allclose(np.stack(raw[:3]).ravel(), expected, atol=2e-12)
            ordinary = training_backward_numpy(cache, g[None, None])
            for i in (3, 4):
                np.testing.assert_allclose(raw[i], ordinary[i], atol=1e-12)

            layer = NBitQKVRosa(b, b, credit_order="full_second", tau=tau, trust_diagonal=0.).double()
            qkv = [torch.tensor(x[None], requires_grad=True) for x in z]
            rng_state = torch.get_rng_state()
            layer._hard_rosa_from_qkv(*qkv).backward(torch.tensor(g[None]))
            self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
            for tensor, ref in zip([*qkv, layer.emb0, layer.emb1], raw[:5]):
                np.testing.assert_allclose(tensor.grad.numpy().ravel(), ref.ravel(), atol=1e-12)

    def test_hidden_rescues_and_third_order_wall(self):
        # No alignment until every mismatch in the only possible word is repaired.
        for distance in (2, 3):
            q = np.ones((1, 1, 2, 4))
            k = q.copy()
            k[0, 0, 0, :distance] *= -1.
            v = q.copy()
            z = np.zeros((1, 4))
            _, cache, _ = training_forward_numpy(q, k, v, z, z+1)
            direction = np.ones((1, 1, 3, 2, 4))
            d, hv, _ = perturbation_numpy(cache, q, direction)
            self.assertFalse(d.any())
            if distance == 2:
                self.assertEqual(np.count_nonzero(hv), 4)
                np.testing.assert_array_equal(hv[hv != 0], 8.)
            else:
                self.assertFalse(hv.any())
            q[0, 0, 1, :distance] *= -1.
            y, _, _ = training_forward_numpy(q, k, v, z, z+1)
            self.assertEqual(y.sum(), 4.)

    def test_contracts(self):
        from conv_rosa_transformer.perturbation import complete_backward_numpy
        from conv_rosa_transformer.rosa_layer import NBitQKVRosa
        q = np.ones((1, 2, 3, 6))
        e = np.ones((2, 6))
        _, cache, _ = training_forward_numpy(q, q, q, e, e)
        with self.assertRaises(ValueError):
            perturbation_numpy(cache, q, q)
        with self.assertRaises(ValueError):
            perturbation_numpy(cache, q*np.nan)
        with self.assertRaises(ValueError):
            complete_backward_numpy(cache, q)
        for kw in (dict(joint_pairs=1), dict(backward_mode="approximate")):
            with self.assertRaises(ValueError):
                NBitQKVRosa(6, 6, credit_order="full_second", **kw)
        for n in (0, 1):
            x = q[:, :, :n, :]
            _, cache, _ = training_forward_numpy(x, x, x, e, e, credit_order="first")
            d, h, _ = perturbation_numpy(cache, x, np.ones((1, 2, 3, n, 6)))
            self.assertFalse(d.any() or h.any())
            np.testing.assert_array_equal(complete_backward_numpy(cache, x)[3], n*e)

    def test_margin_mapper(self):
        import torch
        from conv_rosa_transformer.rosa_layer import NBitQKVRosa
        rng = torch.Generator().manual_seed(105)
        inputs = [torch.randn(2, 10, 8, dtype=torch.double, generator=rng) for _ in range(4)]
        tau = .6
        for order in ("first", "second", "full_second"):
            def gradients(mode):
                fn = NBitQKVRosa(8, 4, tau=tau, credit_order=order, credit_to_logit=mode).double()
                qkv = [x.clone().requires_grad_() for x in inputs[:3]]
                torch.manual_seed(617)
                fn._hard_rosa_from_qkv(*qkv).backward(inputs[3])
                return [x.grad for x in (*qkv, fn.emb0, fn.emb1)]
            identity, mapped = gradients("identity"), gradients("margin")
            for i in range(5):
                want = identity[i]
                if i < 3:
                    want = want/tau/(1 + 4*inputs[i].abs()/tau).square()
                torch.testing.assert_close(mapped[i], want)

    def test_exhaustive_binary_routes(self):
        # Every pair of 4-symbol streams, including ties and overlaps.
        rng = np.random.default_rng(61)
        bits = np.arange(256)[:, None] >> np.arange(8) & 1
        q, k = (2.*bits-1.).reshape(256, 2, 1, 4, 1).transpose(1, 0, 2, 3, 4)
        v, g = rng.normal(size=(2,) + q.shape)
        p = rng.normal(size=(256, 1, 3, 4, 1))
        e0, e1 = np.array([.5]), np.array([-1.5])
        _, cache, _ = training_forward_numpy(q, k, v, e0[None], e1[None])
        d, hv, _ = perturbation_numpy(cache, g, p)
        for i in range(256):
            f, h = brute(np.stack([x[i, 0] > 0 for x in (q, k, v)]), g[i, 0], e0, e1)
            np.testing.assert_allclose(d[i].ravel(), f, atol=1e-12)
            np.testing.assert_allclose(hv[i].ravel(), h @ p[i].ravel(), atol=1e-12)

    def test_joint_route_moment_dense_autograd(self):
        from conv_rosa_transformer.perturbation import complete_backward_numpy
        import torch

        rng = np.random.default_rng(317)
        for b in (1, 3, 8, 64):
            n = 9
            z = rng.normal(size=(3, 2, 2, n, b))
            g = rng.normal(size=z.shape[1:])
            e0, e1 = rng.normal(size=(2, 2, b))
            _, cache, _ = training_forward_numpy(*z, e0, e1, credit_order="first",
                                                 credit_to_logit="identity")
            raw = complete_backward_numpy(cache, g)
            joint = complete_backward_numpy(cache, g, moment_weight=.7)
            q, k, v = [torch.tensor(np.where(x > 0, 1., -1.), requires_grad=True) for x in z]
            p = 2.**(-b)
            age = torch.arange(n-1, dtype=torch.double)
            a = ((1.-p)**(age[:, None]-age)).tril()
            weight = a/a.sum(-1, keepdim=True)
            y = v[..., 1:, :]*torch.tensor(e1)[:, None, :]
            prior = (p/(1.-p))*a.tril(-1) @ y
            dot = q[..., 1:, :] @ k[..., :-1, :].transpose(-1, -2)
            center = weight @ y + ((weight*dot)/b) @ (y-prior)
            (.7*center*torch.tensor(g[..., 1:, :])).sum().backward()
            for j, x in enumerate([q, k, v]):
                np.testing.assert_allclose(joint[j]-raw[j], x.grad.numpy(), atol=2e-11)
            for j in (3, 4):
                np.testing.assert_array_equal(joint[j], raw[j])

    def test_joint_signal_crosses_three_mismatches(self):
        from conv_rosa_transformer.perturbation import complete_backward_numpy
        q = np.ones((1, 1, 2, 4))
        k = q.copy()
        k[0, 0, 0, :3] *= -1
        e0 = np.zeros((1, 4))
        _, cache, _ = training_forward_numpy(q, k, q, e0, e0+1., credit_order="first")
        raw = complete_backward_numpy(cache, q)
        joint = complete_backward_numpy(cache, q, moment_weight=1.)
        self.assertFalse(any(x.any() for x in raw[:3]))
        self.assertTrue(all(x.any() for x in joint[:3]))
