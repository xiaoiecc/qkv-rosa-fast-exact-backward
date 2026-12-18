"""Paired CPU comparison with 4901ef6. See docs/winner-horizon.md."""
import argparse
import csv
import os
import sys
from time import perf_counter

import numpy as np

from benchmark_erasure import (inputs, previous_forward, training_forward_numpy,
                               current, reference)


def kernel(writer):
    writer.writerow(['operation', 'input', 'n', 'bits', 'seed', 'version', 'ms',
                     'maps', 'interactions', 'max_error'])
    # Load both libraries outside the measured region.
    for forward, module in ((previous_forward, reference), (training_forward_numpy, current)):
        z, e, g = inputs(1, 32, 8, 'random')
        module._rank_credit(forward(*z, *e, credit_order='first', credit_to_logit='identity')[1], g)
    widths = (1, 2, 4, 8, 12, 16, 32, 64)
    jobs = [('rank', 'random', n, b, 5)
            for n in (128, 1024, 4096) for b in widths]
    jobs += [(op, 'random', 4096, b, 5)
             for op in ('product', 'first') for b in widths]
    jobs += [('rank', label, 128, b, 5) for b in (4, 8)
             for label in ('imperfect', 'periodic', 'constant')]
    jobs += [(op, 'aligned', n, b, 3) for op in ('rank', 'first')
             for n in (128, 256, 512, 1024, 2048, 4096, 8192, 16384) for b in (4, 8)]
    for op, mode, n, bits, trials in jobs:
        for step in range(trials):
            seed = 83101 + step
            z, e, g = inputs(seed, n, bits, mode)
            cfg = dict(credit_order='first', credit_to_logit='identity')
            compare_old = mode != 'aligned' or n <= 512 or (op == 'first' and n <= 4096)
            caches = {current: training_forward_numpy(*z, *e, **cfg)[1]}
            if compare_old:
                caches[reference] = previous_forward(*z, *e, **cfg)[1]
            p = None
            if op == 'product':
                p = np.random.default_rng(seed+1).normal(size=(1, 1, 3, n, bits))
            versions = ['old', 'one', 'eight'] if compare_old else ['one', 'eight']
            k = step % len(versions)
            results = {}
            for version in versions[k:]+versions[:k]:
                os.environ['ROSA_NUM_THREADS'] = '8' if version == 'eight' else '1'
                module = reference if version == 'old' else current
                cache = caches[module]
                start = perf_counter()
                if op == 'rank':
                    value = module._rank_credit(cache, g)
                else:
                    value = module.perturbation_numpy(cache, g, p)
                results[version] = ((perf_counter()-start)*1000, value)
            ref = results[versions[0]][1]
            for version, (time_ms, result) in results.items():
                error = 0.
                for x, y in zip(ref[:-1], result[:-1]):
                    if x is None and y is None:
                        continue
                    np.testing.assert_allclose(x, y, rtol=2e-10, atol=3e-9, equal_nan=False)
                    error = max(error, float(np.max(np.abs(x-y))))
                stats = result[-1]
                assert stats['nonzero_pair_rows'] == ref[-1]['nonzero_pair_rows']
                writer.writerow([op, mode, n, bits, seed, version, time_ms, stats['stars'],
                                 stats['nonzero_pair_rows'], error])
            sys.stdout.flush()


def training(writer, operation, parallel_ref=False):
    import torch
    from previous.rank_layer import RankQKVRosa
    import complete_training as study
    study.CONFIGS['old'] = RankQKVRosa, {}
    torch.set_num_threads(1)
    tasks = ['copy_lm8', 'copy_lm4']
    threshold = operation != 'training'
    if threshold:
        writer.writerow(['task', 'seed', 'method', 'step', 'last15', 'seconds'])
        methods = ['one' if operation == 'serial' else 'eight', 'soft_margin']
        seeds = range(1401, 1406)
    else:
        writer.writerow(['task', 'seed', 'method', 'train', 'last15', 'validation',
                         'accuracy', 'seconds', *[f'step{i}' for i in range(10, 241, 10)]])
        tasks += ['retrieval', 'retrieval_classification', 'dense_retrieval',
                  'context_recall', 'periodic_copy']
        methods = ['old', 'one', 'eight', 'soft_margin', 'soft']
        if parallel_ref:
            study.CONFIGS['old_eight'] = RankQKVRosa, {}
            methods.insert(2, 'old_eight')
        seeds = range(1501, 1504)
    for task in tasks:
        for seed in seeds:
            data = [study.make_data(task, seed, 6, i) for i in range(240)]
            valid = study.make_data(task, seed, 128, 1000)
            for warmup in ([True, False] if seed == seeds.start else [False]):
                shift = seed % len(methods)
                for m in methods[shift:]+methods[:shift]:
                    os.environ['ROSA_NUM_THREADS'] = '8' if m in ('eight', 'old_eight') else '1'
                    order = 'rank' if m in ('one', 'eight') else m
                    trace = []

                    def observe(step, loss, elapsed):
                        trace.append([task, seed, m, step, loss, elapsed])

                    result = study.train(task, seed, order, data[:10] if warmup else data, valid,
                                         checkpoint=observe if threshold else None)
                    if not warmup:
                        if threshold:
                            writer.writerows(trace)
                        else:
                            writer.writerow([task, seed, m, *result])
                        sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('kernel', 'training', 'threshold', 'serial'))
    action = parser.parse_args().operation
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if action == 'kernel':
        kernel(writer)
    else:
        training(writer, action)
