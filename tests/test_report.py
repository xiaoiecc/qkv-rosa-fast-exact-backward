"""Enumerate median coverage independently of the reporting code."""
import math
import unittest

from research.report_path import median_interval


class ReportTests(unittest.TestCase):
    def test_binomial_coverage(self):
        for n, ranks in ((6, (1, 6)), (8, (1, 8)), (16, (4, 13))):
            lo, hi = median_interval(range(n, 0, -1))
            self.assertEqual((lo, hi), ranks)
            # For a continuous law each mask of samples below the median
            # has probability 2**-n. The median lies between ranks lo and
            # hi exactly when at least lo but fewer than hi samples are below.
            counts = [bin(mask).count("1") for mask in range(2**n)]
            self.assertGreaterEqual(sum(lo <= k < hi for k in counts)/len(counts), .95)
            self.assertLess(sum(lo+1 <= k < hi-1 for k in counts)/len(counts), .95)

    def test_small_sample_cannot_bound_both_tails(self):
        self.assertEqual(median_interval(range(5)), (-math.inf, math.inf))
