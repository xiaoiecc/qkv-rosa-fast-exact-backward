"""Check the joint law independently of the recurrence and its blocking."""
import json
import os
import subprocess
import unittest
from unittest import mock

import numpy as np
import torch

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import perturbation_numpy, witness_credit_numpy
from conv_rosa_transformer.rank_layer import WitnessQKVRosa
from conv_rosa_transformer.rosa_layer import NBitQKVRosa
from tests._support import COVERAGE, EXHAUSTIVE, compile_test


def enumerate_moments(signs, amplitude):
    # Re-run every physical assignment of Q[1:], K[:-1], V[1:].
    # Each retained comparison conditions two uniform signs on their
    # original relative parity. Every other comparison is unrestricted.
    q, k, v = signs
    n, b = q.shape
    size = 3*(n-1)*b
    signs_at = 2*((np.arange(1 << size)[:, None] >> np.arange(size)) & 1)-1
    x, y, z = signs_at.reshape(-1, 3, n-1, b).transpose(1, 0, 2, 3)
    probability = (1+.5*z*v[1:]).prod(axis=(1, 2))/(1 << size)
    numerator = np.zeros((n, b))
    denominator = np.ones(n)
    tests = [(range(b), .5), ((), .5/(b+1))]
    tests += [((j,), .5/(b+1)) for j in range(b)]
    for t in range(1, n):
        for r in range(t):
            eligible = np.ones(len(z), dtype=bool)
            matched = np.ones(len(z), dtype=bool)
            for age in range(r+1):
                parity = x[:, t-age-1]*y[:, r-age]
                unchanged = parity == q[t-age]*k[r-age]
                matched &= (parity == 1).all(axis=1)
                for selected, prior in tests:
                    keep = eligible & unchanged[:, selected].all(axis=1)
                    # Condition under the physical law first, then undo
                    # the chance of an accidental match of unrevealed bits.
                    event = keep & matched
                    mass = prior*probability[event]*2**(b-len(selected))/probability[keep].sum()
                    denominator[t] += mass.sum()
                    numerator[t] += mass @ (2*z[event, r]*amplitude)
                eligible &= unchanged.all(axis=1)
    return numerator, denominator


def cache_for(x, e0, e1):
    return training_forward_numpy(*x, e0, e1, credit_order="first",
                                  credit_to_logit="identity")[1]


class WitnessTest(unittest.TestCase):
    def test_all_physical_assignments(self):
        rng = np.random.default_rng(819)
        for n, b in [(5, 1), (3, 2), (2, 4)]:
            z = rng.choice([-1., 1.], (3, n, b))
            z[0, -1] = z[1, -2]
            z[2, -1] = 1.
            e0, e1 = rng.normal(size=(2, b))
            g = rng.normal(size=(n, b))
            num, den = enumerate_moments(z, e1)
            ref = np.empty_like(z)
            for i in np.ndindex(z.shape):
                other = z.copy()
                other[i] *= -1
                alt, mass = enumerate_moments(other, e1)
                dn, dd = .5*z[i]*(num-alt), .5*z[i]*(den-mass)
                ref[i] = np.sum(g*(dn-num*(dd/den)[:, None])/den[:, None])
            cache = cache_for(z[:, None, None], e0[None], e1[None])
            actual = witness_credit_numpy(cache, g[None, None])
            np.testing.assert_allclose(np.array(actual[:3])[:, 0, 0], ref, atol=2e-12, rtol=2e-12)

        # All four newest comparisons disagree. No one or two physical
        # changes can match. The complete witness moments still have credit.
        z = np.ones((3, 1, 1, 2, 4))
        z[1] *= -1.
        e = np.ones((1, 4))
        cache = cache_for(z, e*0., e)
        g = np.zeros_like(z[0])
        g[0, 0, 1, 0] = 1.
        d, _, stats = perturbation_numpy(cache, g, np.ones((1, 1, 3, 2, 4)))
        self.assertFalse(np.any(d))
        self.assertEqual(stats['nonzero_pair_rows'], 0)
        dq, dk, dv, *_ = witness_credit_numpy(cache, g)
        np.testing.assert_allclose(dq[0, 0, 1], -5./121)
        np.testing.assert_allclose(dk[0, 0, 0], 5./121)
        self.assertAlmostEqual(dv[0, 0, 1, 0], 1./11)

    def test_batch_and_hard_embeddings(self):
        rng = np.random.default_rng(811)
        for b in (1, 3, 8, 64):
            z = rng.normal(size=(3, 3, 2, 97, b))
            z[0, 0, :, 1:] = z[1, 0, :, :-1]
            e0, e1 = rng.normal(size=(2, 2, b))
            g = rng.normal(size=z.shape[1:])
            cache = cache_for(z, e0, e1)
            with mock.patch.dict(os.environ, ROSA_NUM_THREADS="1"):
                serial = witness_credit_numpy(cache, g)
            with mock.patch.dict(os.environ, ROSA_NUM_THREADS="8"):
                parallel = witness_credit_numpy(cache, g)
            for x, y in zip(serial[:-1], parallel[:-1]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(serial[-1], parallel[-1])
            a, c = np.zeros_like(e0), np.zeros_like(e1)
            for i, j, t in np.ndindex(cache.routes.shape):
                r = cache.routes[i, j, t]
                if r < 0:
                    a[j] += g[i, j, t]
                else:
                    c[j] += g[i, j, t]*np.sign(z[2, i, j, r+1])
            np.testing.assert_allclose(serial[3], a)
            np.testing.assert_allclose(serial[4], c)
            with self.assertRaises(ValueError):
                witness_credit_numpy(cache, g*float('nan'))

    def test_hard_forward_and_state(self):
        gen = torch.Generator().manual_seed(19)
        layer = WitnessQKVRosa(16, 8).double()
        old = NBitQKVRosa(16, 8).double()
        old.load_state_dict(layer.state_dict())
        for n in (0, 1, 9):
            x = torch.randn(2, n, 16, dtype=torch.float64, generator=gen, requires_grad=True)
            y = layer(x)
            torch.testing.assert_close(y, old(x), rtol=0, atol=0)
            y.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(set(layer.last_forward_work['backward']),
                             {'equal_blocks', 'neighbor_blocks'})
        with self.assertRaises(TypeError):
            WitnessQKVRosa(8, 4, tau=2.)

    @unittest.skipUnless(EXHAUSTIVE, 'full recurrence across widths')
    def test_full_recurrence(self):
        result = json.loads(subprocess.check_output([str(compile_test('witness'))], text=True))
        self.assertEqual(result['streams'], 1824)
        COVERAGE['witness'] = result
