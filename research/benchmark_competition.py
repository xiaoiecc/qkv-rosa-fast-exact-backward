"""Compare the current core with d898a6e. See docs/competition.md."""
import argparse
import csv
import os
import random
import sys
from time import perf_counter

import numpy as np

from benchmark_erasure import (inputs, previous_forward, training_forward_numpy,
                               current, reference)


def cases():
    widths = (1, 2, 4, 8, 12, 16, 32, 64)
    jobs = [('rank', 'random', n, b, 7) for n in (128, 1024, 4096) for b in widths]
    jobs += [(op, 'random', 4096, b, 3) for op in ('first', 'product') for b in widths]
    jobs += [('rank', label, 128, b, 5) for label in ('imperfect', 'periodic', 'constant')
             for b in (4, 8)]
    jobs += [('rank', 'aligned', n, 8, 5) for n in (512, 4096)]
    jobs += [('rank', label, n, 4, 3) for label in ('promotions', 'plateau', 'two_values')
             for n in (128, 256, 512)]
    random.Random(391).shuffle(jobs)
    return jobs


def sample(seed, n, b, mode):
    z, e, g = inputs(seed, n, b, mode)
    q, k, v = z[:, 0, 0]
    if mode == 'promotions':
        k[:] = q[:] = 1.
        q[:, 0] = -1.
    if mode == 'plateau':
        k[:] = q[:] = v[:] = 1.
        q[::5, 0] = -1.
    if mode == 'two_values':
        k[:] = v[:] = 1.
        k[::2] = v[1::2] = -1.
        q[1:] = k[:-1]
        q[::9, 0] *= -1.
    return z, e, g


def kernels(out, repeat):
    out.writerow(['operation', 'input', 'n', 'bits', 'seed', 'threads', 'old_ms',
                  'new_ms', 'old_maps', 'new_maps', 'interactions', 'max_error'])
    cfg = dict(credit_order='first', credit_to_logit='identity')
    z, e, g = sample(1, 32, 8, 'random')
    for api, forward in [(reference, previous_forward), (current, training_forward_numpy)]:
        api._rank_credit(forward(*z, *e, **cfg)[1], g)
    for op, mode, n, b, count in cases():
        for j in range(count):
            seed = 91301 + j
            z, e, g = sample(seed, n, b, mode)
            caches = {api: f(*z, *e, **cfg)[1] for api, f in
                      [(reference, previous_forward), (current, training_forward_numpy)]}
            assert np.array_equal(caches[reference].routes, caches[current].routes)
            p = None
            if op == 'product':
                p = np.random.default_rng(seed+1).normal(size=(1, 1, 3, n, b))
            limits = [1, 8] if mode == 'random' else [1]
            for threads in (limits[::-1] if j % 2 else limits):
                os.environ['ROSA_NUM_THREADS'] = str(threads)
                extra = 4 if n < 4096 or op == 'first' else 2
                for trial in (range(1, extra+1) if repeat else [0]):
                    order = [reference, current]
                    results = {}
                    for api in order[::-1] if (j+trial) % 2 else order:
                        start = perf_counter()
                        if op == 'rank':
                            res = api._rank_credit(caches[api], g)
                        else:
                            res = api.perturbation_numpy(caches[api], g, p)
                        results[api] = ((perf_counter()-start)*1e3, res)
                    (before, x), (after, y) = results[reference], results[current]
                    assert x[-1]['nonzero_pair_rows'] == y[-1]['nonzero_pair_rows']
                    error = 0.
                    for a, c in zip(x[:-1], y[:-1]):
                        if a is None and c is None:
                            continue
                        np.testing.assert_allclose(a, c, rtol=2e-10, atol=3e-9, equal_nan=False)
                        error = max(error, float(np.max(np.abs(a-c))))
                    out.writerow([op, mode, n, b, seed, threads, before, after, x[-1]['stars'],
                                  y[-1]['stars'], x[-1]['nonzero_pair_rows'], error])
                    sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['kernel', 'repeat', 'training'])
    operation = parser.parse_args().operation
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if operation != 'training':
        kernels(writer, operation == 'repeat')
    else:
        from benchmark_horizon import training
        training(writer, 'training', parallel_ref=True)
