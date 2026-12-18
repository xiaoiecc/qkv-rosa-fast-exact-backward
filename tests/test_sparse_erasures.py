"""Independent checks of the sparse symbol-erasure sweep."""
import json
import subprocess
import unittest

import numpy as np

from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import _contract, perturbation_numpy
from research.erasure_oracle import factor, contract
from tests._support import COVERAGE, EXHAUSTIVE, compile_test
from tests.test_perturbation import brute


class SparseErasureTest(unittest.TestCase):
    @unittest.skipUnless(EXHAUSTIVE, 'exhaustive Q/K strings')
    def test_literal_native_products(self):
        binary = compile_test("sparse_erasures")
        report = json.loads(subprocess.check_output([str(binary)], text=True))
        self.assertEqual(report["streams"], 2**14 + 2**16 + 2**12 + 10)
        COVERAGE["sparse_erasures"] = report

    def test_equal_length_earlier_query_repair(self):
        # The newest key is 00. The only 01 is at end 0. Changing 00
        # to 01 on Q destroys the winner, so the older tie must be kept.
        n, b = 12, 2
        z = np.ones((3, n, b))
        z[0, -1] = z[1, -2] = -1.
        z[0, -2, 1] = z[1, 0, 1] = -1.
        z[2, 1] = -1.
        g = np.zeros((n, b))
        g[-1] = 1.
        self.check_all(z, g)

    def test_restoration_outside_winner(self):
        # Every K is equal. A new Q bit and an old K bit can restore an
        # exact match anywhere, including outside the latest winning key.
        n, b = 12, 4
        z = np.ones((3, n, b))
        z[0, :-1] = -1.
        z[2] = 2.*((np.arange(n)[:, None] >> np.arange(b)) & 1)-1.
        g = np.zeros((n, b))
        g[-1] = 2.**np.arange(b)
        self.check_all(z, g)

    def test_sparse_rows_and_partial_bit_groups(self):
        rng = np.random.default_rng(1332)
        for n, b in [(9, 4), (14, 2), (12, 6), (21, 1)]:
            z = rng.choice([-1., 1.], (3, n, b))
            z[0, 1:] = z[1, :-1]
            z[0, -2, 0] *= -1
            g = np.zeros((n, b))
            g[-1] = rng.integers(-3, 4, b)
            self.check_all(z, g)

    def check_all(self, z, g):
        _, n, b = z.shape
        e0, e1 = np.ones(b), 2.*np.ones(b)
        _, cache, _ = training_forward_numpy(
            *(x[None, None] for x in z), e0[None], e1[None],
            credit_order="first", credit_to_logit="identity")
        d, h = brute(z > 0, g, e0, e1)
        p = ((np.arange(z.size)*11+3) % 17 - 8.).reshape(1, 1, 3, n, b)
        linear, prod, stats = perturbation_numpy(cache, g[None, None], p)
        single = perturbation_numpy(cache, g[None, None])[0]
        np.testing.assert_array_equal(single.ravel(), d)
        np.testing.assert_array_equal(linear.ravel(), d)
        np.testing.assert_array_equal(prod.ravel(), h @ p.ravel())
        self.assertEqual(stats['nonzero_pair_rows'], np.count_nonzero(h)//2)
        mass = np.count_nonzero(h, axis=1)
        wanted = (d+.5*h.sum(axis=1)/np.maximum(mass, 1))*-z.ravel()
        actual = _contract(cache, g[None, None], None, 0., symmetric=True)
        np.testing.assert_allclose(np.array(actual[:3]).ravel(), wanted, atol=1e-12)

    def test_distant_key_promotions(self):
        # An isolated K repair ties all other repairs of the same
        # length. The later key wins. Include a long competing run,
        # an edit inside the baseline and signed V partners.
        for b, period in [(1, 1), (2, 1), (2, 3), (3, 4)]:
            n = 14
            z = np.ones((3, n, b))
            z[0, ::period, 0] = -1.
            z[0, -1, 0] = -1.
            z[2, ::2, 0] = -1.
            g = np.zeros((n, b))
            g[-1] = 2.**np.arange(b)
            self.check_all(z, g)
            z[1, 3, 0] = -1.
            self.check_all(z, g)

    def test_long_repaired_plateau(self):
        # Only the Q repair and repairs on distinct K addresses expose
        # these long prefixes. The unedited output is null.
        n, b = 15, 2
        z = np.ones((3, n, b))
        z[0, -1, 0] = -1.
        g = np.zeros((n, b))
        g[-1] = [2., -5.]
        self.check_all(z, g)

    def test_against_unpruned_erasure_product(self):
        # The dense oracle never consults the index or its prefix cutoffs.
        rng = np.random.default_rng(163)
        for n, b in [(130, 1), (131, 2), (99, 3), (68, 4), (49, 8), (8, 64)]:
            z = rng.choice([-1., 1.], size=(3, 1, 1, n, b))
            z[:2, ..., 4:] = 1.
            e0, e1 = np.zeros((1, b)), np.ones((1, b))
            _, cache, _ = training_forward_numpy(*z, e0, e1)
            p = rng.integers(-5, 6, size=(1, 1, 3, n, b)).astype(float)
            p[:, :, 2] = 0.
            g = np.zeros_like(z[0])
            g[0, 0, -1] = rng.integers(-4, 5, size=b)
            d, hp, _ = perturbation_numpy(cache, g, p)
            first = perturbation_numpy(cache, g)[0]
            np.testing.assert_array_equal(first, d)
            groups = factor(cache.q.ravel()[1:].tolist(), cache.k.ravel()[:-1].tolist(), b)
            scores = z[2, 0, 0] @ g[0, 0, -1]
            scores[0] = 0.

            def adjacent(a):
                return np.stack((a[0, 0, 0, 1:], a[0, 0, 1, :-1])).ravel()

            expected = contract(groups, lambda r: scores[r[1]+1], adjacent(p))
            np.testing.assert_array_equal(adjacent(hp), expected)

    def test_repeated_symbols_share_maps(self):
        n, b = 40, 8
        x = np.ones((1, 1, n, b))
        _, cache, _ = training_forward_numpy(x, x, x, np.zeros((1, b)), np.ones((1, b)))
        p = np.ones((1, 1, 3, n, b))
        _, _, counts = perturbation_numpy(cache, x, p)
        # After address-dependent V interactions all positive ends have
        # one payload. At most two baseline maps plus four anchor maps.
        self.assertLessEqual(counts['stars'], 6*(n-1))

    def test_equal_payloads_do_not_identify_v_coordinates(self):
        # Equal values still have different physical V partners. An early
        # distinct value also tests the boundary of the shorter scan.
        for n, b, boundary in [(9, 2, 0), (11, 2, 3), (11, 1, 4)]:
            z = np.ones((3, n, b))
            z[2, :boundary] = -1.
            g = np.zeros((n, b))
            g[-1] = 2.**np.arange(b)
            self.check_all(z, g)
