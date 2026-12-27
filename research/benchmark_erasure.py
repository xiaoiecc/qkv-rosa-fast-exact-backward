"""Serial CPU comparisons against 14473a4. See docs/sparse-erasures.md."""
import argparse
import csv
import sys
from time import perf_counter
from statistics import median

import numpy as np

from conv_rosa_transformer import perturbation as current
from conv_rosa_transformer.native_training import training_forward_numpy
from previous import perturbation as reference
from previous.native_training import training_forward_numpy as previous_forward


def inputs(seed, n, b, mode):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(3, 1, 1, n, b))
    q, k = z[:2, 0, 0]
    if mode == 'constant':
        q[:] = k[:] = 1.
    if mode == 'periodic':
        k[:] = k[np.arange(n) % 8]
    if mode in ('periodic', 'aligned', 'imperfect'):
        q[1:] = k[:-1]
    if mode == 'imperfect':
        q[::9, 0] *= -1
    e = rng.normal(size=(2, 1, b))
    g = rng.normal(size=z.shape[1:])
    return z, e, g


def measure(out, mode, n, b, trial, operation):
    seed = 83000+trial
    z, e, g = inputs(seed, n, b, mode)
    cfg = dict(credit_order='first', credit_to_logit='identity')
    before = previous_forward(*z, *e, **cfg)[1]
    after = training_forward_numpy(*z, *e, **cfg)[1]
    calls = [(reference, before), (current, after)]
    direction = None
    if operation == 'product':
        direction = np.random.default_rng(seed+1).normal(size=(1, 1, 3, n, b))
    samples, results = [[], []], [None]*2
    for rep in range(10 if operation == 'short' else 1):
        for index in ((0, 1) if (trial+rep) % 2 == 0 else (1, 0)):
            module, cache = calls[index]
            start = perf_counter()
            if operation in ('rank', 'short'):
                results[index] = module._rank_credit(cache, g)
            else:
                results[index] = module.perturbation_numpy(cache, g, direction)
            samples[index].append((perf_counter()-start)*1000)
    timings = list(map(median, samples))
    old, new = results
    assert old[-1]['nonzero_pair_rows'] == new[-1]['nonzero_pair_rows']
    error = 0.
    for x, y in zip(old[:-1], new[:-1]):
        if x is None and y is None:
            continue
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-9)
        error = max(error, float(np.abs(x-y).max()))
    out.writerow([mode, n, b, seed, *timings, old[-1]['stars'], new[-1]['stars'],
                  new[-1]['nonzero_pair_rows'], error])
    sys.stdout.flush()


def kernels(out, operation):
    out.writerow(['mode', 'tokens', 'bits', 'seed', 'previous_ms', 'rank_ms',
                  'old_maps', 'new_maps', 'nonzero_pair_rows', 'max_abs_error'])
    # Trigger library loading outside any measured region.
    z, e, g = inputs(1, 32, 8, 'random')
    for fn, mod in ((previous_forward, reference), (training_forward_numpy, current)):
        cache = fn(*z, *e, credit_order='first', credit_to_logit='identity')[1]
        mod._rank_credit(cache, g)
    sizes = (128, 1024, 4096) if operation == 'rank' else (4096,)
    if operation == 'short':
        sizes = (128,)
    for n in sizes:
        for b in (1, 2, 4, 8, 12, 16, 32, 64):
            for trial in range(5):
                measure(out, 'random', n, b, trial, operation)
    if operation == 'short':
        return
    for mode in ('aligned', 'imperfect', 'periodic', 'constant'):
        for b in (4, 8):
            for trial in range(5):
                measure(out, mode, 128, b, trial, operation)


def training(out):
    import torch
    import complete_training as study
    from previous.rank_layer import RankQKVRosa
    study.CONFIGS['previous'] = (RankQKVRosa, {})
    torch.set_num_threads(1)
    steps = 240
    methods = ['previous', 'rank', 'soft_margin', 'soft']
    out.writerow(['task', 'seed', 'method', 'train', 'last15', 'validation',
                  'accuracy', 'seconds', *[f'step{i}' for i in range(10, steps+1, 10)]])
    for task in ('copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
                 'dense_retrieval', 'context_recall', 'periodic_copy'):
        for seed in range(1501, 1504):
            data = [study.make_data(task, seed, 6, i) for i in range(steps)]
            valid = study.make_data(task, seed, 128, 1000)
            if seed == 1501:
                for m in methods:
                    study.train(task, seed, m, data[:10], valid)
            start = seed % len(methods)
            for m in methods[start:]+methods[:start]:
                values = study.train(task, seed, m, data, valid)
                out.writerow([task, seed, m, *values])
                sys.stdout.flush()


def thresholds(out):
    """Time to first observed trailing loss at or below a fixed target."""
    import torch
    import complete_training as study
    torch.set_num_threads(1)
    out.writerow(['task', 'seed', 'method', 'step', 'last15', 'seconds'])
    for task in ('copy_lm8', 'copy_lm4'):
        for seed in range(1401, 1406):
            batches = [study.make_data(task, seed, 6, i) for i in range(240)]
            valid = study.make_data(task, seed, 128, 1000)
            methods = ['rank', 'soft_margin']
            if seed == 1401:
                for method in methods:
                    study.train(task, seed, method, batches[:10], valid)
            if seed % 2 == 0:
                methods.reverse()
            for method in methods:
                stats = []

                def record(step, loss, elapsed):
                    stats.append((step, loss, elapsed))

                study.train(task, seed, method, batches, valid, checkpoint=record)
                out.writerows((task, seed, method, *row) for row in stats)
                sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operation', choices=('rank', 'train', 'first', 'product', 'thresholds', 'short'),
                        default='rank')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if args.operation == 'train':
        training(writer)
    elif args.operation == 'thresholds':
        thresholds(writer)
    else:
        kernels(writer, args.operation)
