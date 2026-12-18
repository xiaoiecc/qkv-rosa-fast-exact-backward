"""Paired CPU timing of two training objectives. See docs/witness.md."""
import argparse
import csv
import os
import random
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch

from benchmark_competition import sample
from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import witness_credit_numpy
from previous.native_training import training_forward_numpy as old_forward
from previous.perturbation import _rank_credit
from previous.rank_layer import RankQKVRosa as OldRank
import complete_training as study

WIDTHS = (1, 2, 4, 8, 12, 16, 32, 64)
TASKS = ['copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
         'dense_retrieval', 'context_recall', 'periodic_copy']


def grid():
    cases = [('random', n, b, 7) for n in (128, 1024, 4096) for b in WIDTHS]
    cases += [('random', 8192, b, 5) for b in (1, 4, 8, 12, 32, 64)]
    cases += [(label, 128, b, 3) for b in (4, 8)
              for label in ('constant', 'periodic', 'imperfect')]
    cases += [('aligned', 4096, 8, 3), ('promotions', 512, 4, 3)]
    random.Random(1921).shuffle(cases)
    return cases


def kernel(writer):
    writer.writerow(['input', 'n', 'bits', 'seed', 'threads', 'repeat', 'rank_ms',
                     'witness_ms', 'equal_blocks', 'neighbor_blocks', 'old_pairs'])
    options = dict(credit_order='first', credit_to_logit='identity')
    z, e, g = sample(71, 64, 8, 'random')
    for f, op in [(old_forward, _rank_credit), (training_forward_numpy, witness_credit_numpy)]:
        op(f(*z, *e, **options)[1], g)
    for mode, n, b, count in grid():
        for j in range(count):
            z, e, g = sample(96101+j, n, b, mode)
            cache = [f(*z, *e, **options)[1] for f in (old_forward, training_forward_numpy)]
            np.testing.assert_array_equal(cache[0].routes, cache[1].routes)
            for threads in ([1, 8] if j % 2 == 0 else [8, 1]):
                os.environ['ROSA_NUM_THREADS'] = str(threads)
                repeats = 5 if n <= 128 else 3 if n == 1024 else 1
                times = [[], []]
                results = [None, None]
                for rep in range(repeats):
                    for i in ((1, 0) if (rep+j) % 2 else (0, 1)):
                        fn = (_rank_credit, witness_credit_numpy)[i]
                        start = perf_counter()
                        results[i] = fn(cache[i], g)
                        times[i].append((perf_counter()-start)*1000)
                old, new = results
                for result in results:
                    assert all(np.isfinite(a).all() for a in result[:-1])
                for a, c in zip(old[3:5], new[3:5]):
                    np.testing.assert_allclose(a, c, atol=1e-11, rtol=1e-11)
                writer.writerow([mode, n, b, 96101+j, threads, repeats, *map(median, times),
                                 new[-1]['equal_blocks'], new[-1]['neighbor_blocks'],
                                 old[-1]['nonzero_pair_rows']])
                sys.stdout.flush()


def timing(writer):
    writer.writerow(['task', 'seed', 'order', 'train', 'last15', 'validation',
                     'accuracy', 'seconds', *[f'step{i}' for i in range(10, 241, 10)]])
    study.CONFIGS['old'] = OldRank, {}
    methods = ['old', 'witness', 'old8', 'witness8', 'soft', 'soft_margin']
    for task in TASKS:
        for seed in range(1811, 1814):
            data = [study.make_data(task, seed, 6, i) for i in range(240)]
            valid = study.make_data(task, seed, 128, 1000)
            shift = seed % len(methods)
            for warm in ([True, False] if seed == 1811 else [False]):
                for name in methods[shift:] + methods[:shift]:
                    os.environ['ROSA_NUM_THREADS'] = '8' if name.endswith('8') else '1'
                    result = study.train(task, seed, name.rstrip('8'), data[:10] if warm else data, valid)
                    if not warm:
                        writer.writerow([task, seed, name, *result])
                        sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['kernel', 'timing'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    (kernel if args.command == 'kernel' else timing)(writer)
