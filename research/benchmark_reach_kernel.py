"""Paired random-QKV credit timings. Supply the parent build's shared library."""
import argparse
import csv
import ctypes
import os
from statistics import mean, median
import sys
from time import process_time_ns

import numpy as np
import torch

from complete_training import soft_carrier
from conv_rosa_transformer import subset
from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import witness_credit_numpy


def run(n, b, previous, cyclic=False):
    rng = np.random.default_rng(19681+n*100+b)
    q, k, v, grad = rng.normal(size=(4, 1, 1, n, b))
    e = np.ones((1, b))
    _, cache, _ = training_forward_numpy(q, k, v, e*0., e, credit_order="first",
                                         credit_to_logit="identity")
    args = [torch.tensor(x, dtype=torch.float32, requires_grad=True) for x in (q, k, v)]
    adj = torch.tensor(grad, dtype=torch.float32)
    current = subset._library

    def call(i):
        # Only the shared library changes between column zero and one.
        # Keep the handle switch outside the measurement.
        subset._library = (lambda: previous) if i == 1 else current
        try:
            start = process_time_ns()
            result = methods[i]()
            return (process_time_ns()-start)*1.e-6, result
        finally:
            subset._library = current

    methods = (lambda: subset._scores(cache, grad), lambda: subset._scores(cache, grad),
               lambda: witness_credit_numpy(cache, grad),
               lambda: torch.autograd.grad(soft_carrier(*args), args, adj))
    a, c = call(0)[1], call(1)[1]
    errors = []
    for x, y in zip(a, c):
        np.testing.assert_allclose(x, y, rtol=2.e-12, atol=2.e-12)
        errors.append(float(np.abs(x-y).max()))
    call(2)
    call(3)
    samples = [[] for _ in methods]
    # A cyclic rotation leaves the same predecessor in most trials.
    # The balanced design puts every ordered pair next to each other
    # once per square, with each method first and last once as well.
    square = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    orders = square*2
    calls = max(1, (512//n)**2)
    if cyclic:  # Reproduce the parent measurement protocol for comparison.
        orders = [[(i+j) % 4 for j in range(4)] for i in range(5)]
        calls = 1
    for order in orders:
        for idx in order:
            samples[idx].append(mean(call(idx)[0] for _ in range(calls)))
    return n, b, *(median(v) for v in samples), max(errors)


def parity(previous):
    """Probe every packed width, independent of the paired timing grid."""
    from types import SimpleNamespace
    rng = np.random.default_rng(72)
    maximum = 0.
    count = 0
    current = subset._library
    try:
        for n in (1, 2, 16, 31, 32, 33, 34, 63, 64, 65, 66, 97):
            for b in range(1, 65):
                high = 1 << b
                q, k = rng.integers(high, size=(2, n), dtype=np.uint64)
                v = rng.integers(2, size=(n, b), dtype=np.uint8)
                g = rng.normal(size=(1, 1, n, b))
                e, h = rng.normal(size=(2, 1, b))
                cache = SimpleNamespace(q_logits=g, q=q, v_bits=v, emb0=e, emb1=h,
                                        routes=np.full(n, -1, dtype=np.int32))
                shifted = np.roll(q, -1)
                for key in (k, shifted, shifted ^ np.uint64(high-1), np.full_like(k, k[0])):
                    cache.k = key
                    subset._library = lambda: previous
                    ref = subset._scores(cache, g)[0]
                    subset._library = current
                    actual = subset._scores(cache, g)[0]
                    diff = np.abs(actual-ref)
                    if not (diff < 2.e-12*(1+np.abs(ref))).all():
                        raise AssertionError((n, b, diff.max()))
                    maximum = max(maximum, float(diff.max()))
                    count += 1
    finally:
        subset._library = current
    print("comparisons", count, "max absolute error", maximum)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous_library')
    parser.add_argument('--check-all', action='store_true')
    parser.add_argument('--cyclic', action='store_true')
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    previous = ctypes.CDLL(args.previous_library)
    if args.check_all:
        parity(previous)
        sys.exit(0)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('length bits current_ms previous_ms witness_ms soft_ms max_abs_error'.split())
    for length in (64, 256, 1024, 2048):
        for bits in (1, 2, 4, 8, 16, 32, 64):
            writer.writerow(run(length, bits, previous, args.cyclic))
            sys.stdout.flush()
