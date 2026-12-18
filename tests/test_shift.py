"""Independent physical shift enumeration and PyTorch differentiation."""
import itertools
import json
import os
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
import torch

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import shift_credit_numpy
from conv_rosa_transformer.rank_layer import ShiftQKVRosa
from conv_rosa_transformer.rosa_layer import NBitQKVRosa
from tests._support import COVERAGE, EXHAUSTIVE, compile_test


def reference(z, e0, e1, g):
    # Decode all ordered pairs of physical masks on the current signs.
    # Do not use XOR differences, hash tables, range sums or native routes.
    q, k, v = (torch.tensor(a, requires_grad=True) for a in z)
    amp, empty = map(torch.tensor, (e1, e0))
    n, b = q.shape
    masks = np.array(list(itertools.product([-1, 1], repeat=b)))
    routes = [[] for _ in range(n)]
    base = [-1]*n
    for a, c in itertools.product(masks, masks):
        x, y = z[0]*a, z[1]*c
        for t in range(1, n):
            best = (0, -1)
            for r in range(t):
                h = 0
                while h <= r and (x[t-h] == y[r-h]).all():
                    h += 1
                if h:
                    best = max(best, (h, r))
            if (a == 1).all() and (c == 1).all():
                base[t] = best[1]
            if best[0]:
                routes[t].append(best)

    objective = (q.sum()+k.sum()+v.sum())*0.
    for t in range(1, n):
        # Each relative shift appears once per common mask. The two
        # units of null mass have the same common-mask multiplicity.
        num = 2*len(masks)*empty
        den = 2*len(masks)
        for h, r in routes[t]:
            eq = (1+q[t]*k[r])/2
            w = (1+eq.sum())/(1+b)
            for d in range(1, h+1):
                comparisons = q[t-d+1:t+1]*k[r-d+1:r+1]
                w = w+((1+comparisons)/2).prod()
            num = num+w*amp*v[r+1]
            den = den+w
        y = num/den
        adj = torch.tensor(g[t])
        a = base[t]
        if a >= 0 and g[t].any() and any(
            0 < u < n and base[u] >= 0 and g[u].any() and base[u]-u == a-t
            for u in (t-1, t+1)
        ):
            p = v[a+1].detach()*amp
            if p.square().sum() > 0:
                adj = adj-(adj@p).clamp_min(0)*p/(p@p)
        # Only routing uses the projection. Get the full V adjoint
        # separately so there is no need to differentiate the projection.
        objective = objective+adj@y
        if t == 1:
            payload = torch.tensor(g[t])@y
        else:
            payload = payload+torch.tensor(g[t])@y
    dq, dk = torch.autograd.grad(objective, (q, k), retain_graph=True)
    dv, = torch.autograd.grad(payload, (v,))
    return np.array([dq.numpy(), dk.numpy(), dv.numpy()])


def cache_for(z, e0, e1):
    return training_forward_numpy(*z, e0, e1, credit_order="first",
                                  credit_to_logit="identity")[1]


class ShiftTest(unittest.TestCase):
    def test_physical_masks(self):
        rng = np.random.default_rng(58102)
        for n, b in [(7, 1), (6, 2), (5, 3), (4, 4)]:
            for mode in (0, 1, 2):
                z = rng.choice([-1., 1.], (3, n, b))
                if mode:
                    z[0, 1:] = z[1, :-1]
                if mode == 2:
                    z[0, 1:, 0] *= -1
                e0, e1 = rng.normal(size=(2, b))
                g = rng.normal(size=(n, b))
                g[2] = 0.
                ref = reference(z, e0, e1, g)
                c = cache_for(z[:, None, None], e0[None], e1[None])
                actual = shift_credit_numpy(c, g[None, None])
                np.testing.assert_allclose(np.array(actual[:3])[:, 0, 0], ref,
                                           atol=2e-12, rtol=2e-12)

    def test_winner_displaces_latest_and_far_mask(self):
        # Last Q suffix (+,-) maps to (-,+) at end 1. End 2 is newer
        # and matches just the final word. It must lose this whole class.
        z = np.ones((3, 1, 1, 4, 4))
        z[1, 0, 0, 0] = -1.
        z[0, 0, 0, 3] = -1.
        e = np.ones((1, 4))
        g = np.zeros_like(z[0])
        g[0, 0, -1, 0] = 1.
        c = cache_for(z, e*0, e)
        result = shift_credit_numpy(c, g)
        self.assertGreater(result[-1]['winner_changes'], 0)
        self.assertGreater(result[2][0, 0, 2, 0], 0.)
        self.assertEqual(result[2][0, 0, 3, 0], 0.)
        # One four-bit mismatch with no one- or two-bit repair.
        c = cache_for(z[:, :, :, 2:], e*0, e)
        dq, dk, dv = shift_credit_numpy(c, g[:, :, 2:])[:3]
        np.testing.assert_allclose(dq[0, 0, -1], 5./121)
        np.testing.assert_allclose(dk[0, 0, 0], -5./121)
        self.assertAlmostEqual(dv[0, 0, 1, 0], 1./11)

    def test_hard_read_and_threading(self):
        rng = np.random.default_rng(4910)
        for b in (1, 4, 7, 16, 64):
            z = rng.normal(size=(3, 3, 2, 113, b))
            z[0, 0, :, 1:] = z[1, 0, :, :-1]
            e0, e1 = rng.normal(size=(2, 2, b))
            c = cache_for(z, e0, e1)
            g = rng.normal(size=z[0].shape)
            with patch.dict(os.environ, ROSA_NUM_THREADS='1'):
                a = shift_credit_numpy(c, g)
            with patch.dict(os.environ, ROSA_NUM_THREADS='8'):
                other = shift_credit_numpy(c, g)
            for x, y in zip(a[:-1], other[:-1]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(a[-1], other[-1])
            ge0, ge1 = np.zeros_like(e0), np.zeros_like(e1)
            for i, j, t in np.ndindex(c.routes.shape):
                r = c.routes[i, j, t]
                if r < 0:
                    ge0[j] += g[i, j, t]
                else:
                    ge1[j] += g[i, j, t]*np.sign(z[2, i, j, r+1])
            np.testing.assert_allclose(a[3], ge0)
            np.testing.assert_allclose(a[4], ge1)
            with self.assertRaises(ValueError):
                shift_credit_numpy(c, g*np.nan)

    def test_torch(self):
        torch.manual_seed(408)
        layer = ShiftQKVRosa(16, 8).double()
        old = NBitQKVRosa(16, 8).double()
        old.load_state_dict(layer.state_dict())
        for n in (0, 1, 17):
            x = torch.randn(3, n, 16, dtype=torch.float64, requires_grad=True)
            y = layer(x)
            torch.testing.assert_close(y, old(x), rtol=0., atol=0.)
            y.square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(set(layer.last_forward_work['backward']),
                             {'difference_hits', 'winner_changes'})
        with self.assertRaises(TypeError):
            ShiftQKVRosa(16, 8, slope=1.)

    @unittest.skipUnless(EXHAUSTIVE, 'dense comparison at all widths')
    def test_dense(self):
        result = json.loads(subprocess.check_output([str(compile_test('shift'))], text=True))
        self.assertEqual(result['streams'], 1636)
        COVERAGE['shift'] = result
