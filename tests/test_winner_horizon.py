"""Check endpoint compression, plane adjoints and split reductions."""
import os
from unittest import TestCase, mock

import numpy as np

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import (
    _contract, _rank_credit, complete_backward_numpy, perturbation_numpy)
from research.erasure_oracle import factor, contract


def cache_for(z):
    e = np.ones((z.shape[2], z.shape[-1]))
    return training_forward_numpy(*z, np.zeros_like(e), e, credit_order='first',
                                  credit_to_logit='identity')[1]


class WinnerHorizonTests(TestCase):
    def test_later_tie_needs_an_extra_symbol(self):
        # Two matches of lengths 5 and 2. A cut at exactly 2 creates
        # a spurious tie in favour of the newer payload.
        n, b = 10, 8
        k = np.array([15, 240, 51, 204, 0, 255, 255, 204, 0, 255])
        q = np.array([255]*5 + k[:5].tolist())
        z = np.ones((3, 1, 1, n, b))
        z[:2, 0, 0] = 2*((np.stack([q, k])[..., None] >> np.arange(b)) & 1)-1
        z[2, 0, 0, 9] = -1
        c = cache_for(z)
        g = np.zeros_like(z[0])
        g[0, 0, -1, 0] = 1.
        first, _, _ = perturbation_numpy(c, g)
        d, _, _ = perturbation_numpy(c, g, np.ones((1, 1, 3, n, b)))
        np.testing.assert_array_equal(first, d)
        np.testing.assert_array_equal(d[0, 0, 0, 7], -2.)
        np.testing.assert_array_equal(d[0, 0, 0, 6], 0.)

    def test_old_default_does_not_leak_into_weak_repairs(self):
        # Seed 61, row 29 of the stress test. Repair owners were
        # registered before the unedited winner was shortened.
        n, b, t = 35, 7, 29
        rng = np.random.default_rng(61)
        z = rng.standard_normal(size=(3, 1, 1, n, b))
        z[0, 0, 0, 1:] = z[1, 0, 0, :-1]
        z[0, 0, 0, -1, -2:] *= -1
        c = cache_for(z)
        g = np.zeros_like(z[0])
        g[0, 0, t] = 2.**np.arange(b)
        p = rng.integers(-4, 5, (1, 1, 3, n, b)).astype(float)
        p[:, :, 2] = 0
        d, hp, work = perturbation_numpy(c, g, p)
        np.testing.assert_array_equal(d, perturbation_numpy(c, g)[0])
        self.assertLess(work['stars'], 2*t)
        f = factor(c.q[0, 0, 1:t+1].tolist(), c.k[0, 0, :t].tolist(), b)
        scores = np.where(z[2, 0, 0] > 0, 1., -1.) @ g[0, 0, t]
        scores[0] = 0

        def active(x):
            return np.stack([x[0, 0, 0, 1:t+1], x[0, 0, 1, :t]]).ravel()

        np.testing.assert_array_equal(active(hp), contract(f, lambda r: scores[r[1]+1], active(p)))

    def test_long_competitors_visible_only_after_repairs(self):
        # The copied phrase can be an earlier key, with a newer rival
        # matching its edited last word. Exercise both a unique long
        # repair and two long competitors that require more than one block.
        rng = np.random.default_rng(1317)
        for repeats, edits in ((1, 1), (1, 2), (2, 1), (2, 2)):
            b, length = 6, 47
            n = repeats*length+2
            z = rng.choice([-1., 1.], size=(3, 1, 1, n, b))
            q, k = z[:2, 0, 0]
            if repeats == 2:
                k[length:2*length] = k[:length]
                k[length+1, 4] *= -1
            q[-length:] = k[:length]
            q[-1, :edits] *= -1
            k[-2] = q[-1]
            c = cache_for(z)
            g = np.zeros_like(z[0])
            g[0, 0, -1] = 2.**np.arange(b)
            p = rng.integers(-5, 6, (1, 1, 3, n, b)).astype(float)
            p[:, :, 2] = 0.
            d, hp, _ = perturbation_numpy(c, g, p)
            np.testing.assert_array_equal(d, perturbation_numpy(c, g)[0])
            f = factor(c.q.ravel()[1:].tolist(), c.k.ravel()[:-1].tolist(), b)
            scores = z[2, 0, 0] @ g[0, 0, -1]
            scores[0] = 0.

            def active(x):
                return np.stack([x[0, 0, 0, 1:], x[0, 0, 1, :-1]]).ravel()

            expected = [scores[s[1]+1]-scores[f[0][1]+1] for s in f[1]]
            np.testing.assert_array_equal(active(d), expected)
            np.testing.assert_array_equal(active(hp), contract(f, lambda r: scores[r[1]+1], active(p)))

    def test_plane_against_two_vector_recurrence(self):
        # Independent dense reference using both pre-update innovations.
        rng = np.random.default_rng(7241)
        n = 180
        for b in (1, 2, 7, 8, 16, 32, 64):
            z = rng.normal(size=(3, 1, 1, n, b))
            c = cache_for(z)
            g = rng.normal(size=z.shape[1:])
            local = _contract(c, g, None, 0., symmetric=True)
            all_terms = _rank_credit(c, g)
            q, k, v = z[:, 0, 0] > 0
            p = 2.**(1-b)
            m = 0.
            s = np.zeros((2, b, b))
            before = np.zeros((n, 2, b, b))
            a = np.zeros((n, b))
            want = np.zeros((3, n, b))
            idx = np.arange(b)
            for t in range(1, n):
                m = 1+(1-p/2)*m
                a[t] = g[0, 0, t]/(m*b)
                h = k[t-1].astype(int)
                before[t] = (2.*v[t]-1)-p*s
                s[h, idx] += before[t, h, idx]
                want[0, t] = (s[1]-s[0]) @ a[t]
            s.fill(0.)
            for t in range(n-1, 0, -1):
                h = k[t-1].astype(int)
                s[q[t].astype(int), idx] += a[t]
                minus, plus = (s*before[t]).sum(-1)
                want[1, t-1] = plus-minus
                want[2, t] = 2*s[h, idx].sum(0)
                s[h, idx] *= 1-p
            got = np.stack([x-y for x, y in zip(all_terms[:3], local[:3])])[:, 0, 0]
            np.testing.assert_allclose(got, want, rtol=2e-11, atol=2e-11)

    def test_ordered_lanes(self):
        rng = np.random.default_rng(781)
        n = 337
        for batch, groups, b in ((1, 1, 1), (1, 1, 8), (1, 1, 17),
                                 (1, 1, 64), (3, 2, 4)):
            z = rng.normal(size=(3, batch, groups, n, b))
            c = cache_for(z)
            g = rng.normal(size=z.shape[1:])
            p = rng.standard_normal((batch, groups, 3, n, b))

            def results(limit):
                with mock.patch.dict(os.environ, ROSA_NUM_THREADS=str(limit)):
                    return (_rank_credit(c, g), perturbation_numpy(c, g, p),
                            complete_backward_numpy(c, g, trust_diagonal=.13, moment_weight=1.))

            for a, x, repeat in zip(results(1), results(8), results(8)):
                self.assertEqual(a[-1], x[-1])
                for old, new, again in zip(a[:-1], x[:-1], repeat[:-1]):
                    np.testing.assert_array_equal(new, again)
                    np.testing.assert_allclose(new, old, rtol=1e-10, atol=2e-10)
