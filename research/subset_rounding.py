"""Separate a scale change from the rounding of its significand in float32."""
import argparse
import csv
from multiprocessing import get_context
import os
import sys

import torch

from benchmark_subset import TASKS, base, build
from conv_rosa_transformer.rosa_core import _library


@torch.no_grad()
def init(pair, seed):
    gen = torch.Generator().manual_seed(seed)
    for (_, wide), (_, narrow) in zip(pair[0][1]._layers, pair[1][1]._layers):
        for a, b in zip(wide, narrow):
            scale = 10.**(torch.rand(a.out_features, generator=gen)*12-6)
            fraction, _ = torch.frexp(scale)
            for mod, factor in ((a, scale), (b, 2*fraction)):
                mod.weight.mul_(factor[:, None])
                if mod.bias is not None:
                    mod.bias.mul_(factor)


@torch.no_grad()
def gap(a, b):
    return max((x-y).abs().max().item() for x, y in zip(a.parameters(), b.parameters()))


@torch.no_grad()
def valid(m, task, seed):
    m.eval()
    if task == 'code':
        code = base.code
        return sum(len(x)*code.loss(m, x).item() for x in code.valid.split(32))/len(code.valid)
    return base.criterion(m, *base.study.make_data(task, seed, 128, 1000), task).item()


def run(job):
    task, seed = job
    models = [build(task, seed) for _ in range(3)]
    init(models[1:], 99 if seed == 19631 else seed+1000)
    steps = 512 if task == 'code' else 240
    first = 0
    unequal = 0
    train = [0., 0., 0.]
    for index, (x, y) in enumerate(base.batches(task, seed, steps), 1):
        preds = []
        for i, (model, step, opt) in enumerate(models):
            step.zero_grad()
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            preds.append(pred.detach())
            loss = base.study.criterion(pred, y, 'copy_lm8' if task == 'code' else task)
            train[i] += loss.item()
            loss.backward()
            opt.step()
            step.step()
        if not torch.equal(preds[0], preds[1]):
            first = first or index
            unequal += 1
        if index == 1:
            delta = gap(models[0][0], models[1][0])
        if not torch.equal(preds[1], preds[2]) or gap(models[1][0], models[2][0]) != 0.:
            raise AssertionError((job, index, 'exponent effect'))
    return (task, seed, steps, first, unequal, delta, train[0]/steps, train[1]/steps,
            valid(models[0][0], task, seed), valid(models[1][0], task, seed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    _library()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('task seed steps first_changed unequal first_step_gap train scaled_train validation scaled_validation'.split())
    jobs = [(t, s) for s in (*range(19601, 19609), 19631) for t in ('code', *TASKS)]
    with get_context('fork' if sys.platform == 'linux' else 'spawn').Pool(
            args.workers, initializer=base.code.setup) as pool:
        for row in pool.imap(run, jobs):
            writer.writerow(row)
            sys.stdout.flush()
