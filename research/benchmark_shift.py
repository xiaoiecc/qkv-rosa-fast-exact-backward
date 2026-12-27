"""CPU evaluation of shared-shift credit. See docs/shift.md for commands."""
import argparse
import csv
from multiprocessing import get_context
import os
import random
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

import complete_training as study
from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import _rank_credit, shift_credit_numpy, witness_credit_numpy
from conv_rosa_transformer.rosa_core import _library

ORDERS = ('shift', 'witness', 'rank', 'soft', 'soft_margin')
TASKS = ('copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
         'dense_retrieval', 'context_recall', 'periodic_copy')
SEEDS = range(19101, 19117)
REPLICATION = range(19201, 19217)
WIDTHS = (1, 2, 4, 8, 12, 16, 32, 64)


def unprojected(cache, grad):
    """Diagnostic using the same kernel. Neither half has adjacent active rows."""
    rows = []
    for parity in (0, 1):
        part = grad.copy()
        part[:, :, parity::2] = 0.
        rows.append(shift_credit_numpy(cache, part))
    return (*[x+y for x, y in zip(rows[0][:-1], rows[1][:-1])], rows[0][-1])


def paired(job):
    task, seed, replicate = job
    torch.set_num_threads(1)
    data = [study.make_data(task, seed, 6, step) for step in range(240)]
    valid = study.make_data(task, seed, 128, 1000)
    offset = seed % len(ORDERS)
    rows = []
    for order in ORDERS[offset:] + ORDERS[:offset]:
        result = study.train(task, seed, order, data, valid)
        # Keep elapsed time out of the multi-process comparison.
        rows.append([task, seed, order, *[format(v, '.9g') for v in result[:4]]])
    if replicate:
        from unittest.mock import patch
        with patch('conv_rosa_transformer.rosa_layer.shift_credit_numpy', unprojected):
            result = study.train(task, seed, 'shift', data, valid)
        rows.append([task, seed, 'unprojected', *[format(v, '.9g') for v in result[:4]]])
    return rows


def training(writer, workers, replicate):
    writer.writerow(['task', 'seed', 'order', 'train', 'last15', 'validation', 'accuracy'])
    seeds = REPLICATION if replicate else SEEDS
    jobs = [(task, seed, replicate) for seed in seeds for task in TASKS]
    # Avoid concurrent compiles with a cold source tree.
    _library()
    with get_context('spawn' if sys.platform != 'linux' else 'fork').Pool(workers) as pool:
        for rows in pool.imap(paired, jobs):
            writer.writerows(rows)
            sys.stdout.flush()


def grid():
    jobs = [('random', t, b, 7) for b in WIDTHS for t in (128, 1024, 4096)]
    jobs += [('random', 8192, b, 3) for b in WIDTHS]
    jobs += [(kind, 128, b, 3) for b in (4, 8)
             for kind in ('constant', 'periodic', 'imperfect')]
    # Larger nonrandom stress cases compare against Witness alone.
    jobs += [(kind, 4096, 8, 3) for kind in ('constant', 'periodic', 'aligned')]
    random.Random(2481).shuffle(jobs)
    return jobs


def sample(label, seed, n, b):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(3, 1, 1, n, b))
    q, k = z[:2, 0, 0]
    if label == 'constant':
        q[:] = k[:] = 1.
    if label == 'periodic':
        k[:] = k[np.arange(n) % 8]
    if label in ('periodic', 'aligned', 'imperfect'):
        q[1:] = k[:-1]
    if label == 'imperfect':
        q[::9, 0] *= -1
    e = rng.normal(size=(2, 1, b))
    g = rng.normal(size=z.shape[1:])
    c = training_forward_numpy(*z, *e, credit_order='first', credit_to_logit='identity')[1]
    return c, g


def kernel(writer):
    writer.writerow(['input', 'n', 'b', 'seed', 'repeats', 'shift_ms', 'witness_ms',
                     'rank_ms', 'difference_hits', 'winner_changes'])
    methods = [shift_credit_numpy, witness_credit_numpy, _rank_credit]
    c, g = sample('random', 71, 64, 8)
    for op in methods:
        op(c, g)
    for label, n, b, count in grid():
        size = 2 if n == 4096 and label != 'random' else 3
        for j in range(count):
            seed = 96101+j
            c, g = sample(label, seed, n, b)
            repeats = 9 if n <= 128 else 3 if n <= 1024 else 1
            times, results = [[] for _ in range(size)], [None]*size
            for rep in range(repeats):
                for idx in range(size):
                    i = (j+rep+idx) % size
                    start = perf_counter()
                    results[i] = methods[i](c, g)
                    times[i].append((perf_counter()-start)*1000)
            for result in results:
                assert all(np.isfinite(x).all() for x in result[:-1])
                for a, u in zip(result[3:5], results[0][3:5]):
                    np.testing.assert_allclose(a, u, rtol=1e-11, atol=1e-11)
            stats = results[0][-1]
            writer.writerow([label, n, b, seed, repeats, *[format(median(t), '.8g') for t in times],
                             *([''] if size == 2 else []), stats['difference_hits'], stats['winner_changes']])
            sys.stdout.flush()


def timing(writer):
    writer.writerow(['task', 'seed', 'order', 'seconds', 'validation', 'accuracy'])
    for task in TASKS:
        for seed in SEEDS[:3]:
            data = [study.make_data(task, seed, 6, step) for step in range(240)]
            valid = study.make_data(task, seed, 128, 1000)
            offset = seed % len(ORDERS)
            order = ORDERS[offset:] + ORDERS[:offset]
            if seed == SEEDS[0]:
                for name in order:
                    study.train(task, seed, name, data[:10], valid)
            for name in order:
                _, _, loss, acc, seconds, *_ = study.train(task, seed, name, data, valid)
                writer.writerow([task, seed, name, format(seconds, '.8g'),
                                 format(loss, '.9g'), format(acc, '.9g')])
                sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['loss', 'replication', 'kernel', 'timing'])
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['ROSA_NUM_THREADS'] = '1'
    out = csv.writer(sys.stdout, lineterminator='\n')
    if args.command in ('loss', 'replication'):
        training(out, args.workers, args.command == 'replication')
    elif args.command == 'kernel':
        kernel(out)
    else:
        timing(out)
