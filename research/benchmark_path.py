"""Paired projection-path and scale controls. Commands in docs/projection-path.md."""
import argparse
import copy
import csv
from functools import partial
from multiprocessing import get_context
import os
import sys
from time import process_time

import torch

from benchmark_shift import SEEDS, REPLICATION, TASKS
import complete_training as study
from conv_rosa_transformer.rosa_core import _library
from path_training import layer_of, objective, projections, refine, snapshot
import shift_code_lm as code


@torch.no_grad()
def unit_rows(layer):
    """Change the scale of each nonzero affine row once, before AdamW."""
    for mod in dict.fromkeys(projections(layer)):
        w, b = mod.weight, mod.bias
        norm = (w.square().sum(-1) + (b.square() if b is not None else 0.)).sqrt()
        norm[norm == 0] = 1.
        w.div_(norm[:, None])
        if b is not None:
            b.div_(norm)


def make_model(task, seed, order):
    torch.manual_seed(seed)
    method, _, control = order.partition(':')
    base = 'witness' if method == 'path' else method
    if task == 'code':
        layer, settings = study.CONFIGS[base]
        m = code.RosaTransformer(256, channels=32, n_layers=2, n_bits=8, max_seq_len=code.LEN,
                                 tie_qk=True, rosa_factory=partial(layer, **settings))
    else:
        m = study.make_model(task, base)
    layers = [block.rosa for block in m.blocks] if hasattr(m, 'blocks') else [m.rosa]
    for layer in layers:
        if control == 'unit':
            unit_rows(layer)
        elif control == 'split':
            layer.k_proj = copy.deepcopy(layer.q_proj)
        elif control == 'off':
            layer.forward = lambda x: torch.zeros_like(x)
        elif control == 'decay':
            # A zero gradient still leaves AdamW's decoupled weight decay.
            for mod in dict.fromkeys(projections(layer)):
                for parameter in mod.parameters():
                    parameter.register_hook(torch.zeros_like)
            run = layer.forward
            layer.forward = lambda x, run=run: run(x.detach())
        elif control == 'stop':
            # Block both the projection and input credit, keeping the hard
            # read, embeddings, output projection and residual graph.
            for p in projections(layer):
                p.requires_grad_(False)
            run = layer.forward
            layer.forward = lambda x, run=run: run(x.detach())
        elif control:
            raise ValueError(control)
    lr = .003 if task == 'code' else .005 if task.startswith('copy_lm') else .017
    return m, torch.optim.AdamW(m.parameters(), lr=lr)


def batches(task, seed, steps):
    if task == 'code':
        gen = torch.Generator().manual_seed(seed + 10000)
        for ids in torch.randint(len(code.train), (steps, code.BATCH), generator=gen):
            batch = code.train[ids]
            yield batch[:, :-1], batch[:, 1:]
    else:
        for i in range(steps):
            yield study.make_data(task, seed, 6, i)


def criterion(m, x, y, task):
    return study.criterion(m(x), y, 'copy_lm8' if task == 'code' else task)


def train(job):
    task, seed, order = job[:3]
    timing = len(job) == 4
    m, opt = make_model(task, seed, order)
    layer = layer_of(m)
    use_path = order.partition(':')[0] == 'path'
    losses = []
    selected = 0
    steps, tail = (code.STEPS, 32) if task == 'code' else (240, 15)
    data = list(batches(task, seed, steps))
    start = process_time()
    for x, y in data:
        opt.zero_grad(set_to_none=True)
        loss = criterion(m, x, y, task)
        losses.append(loss.item())
        loss.backward()
        if use_path:
            old = snapshot(layer)
        opt.step()
        if use_path:
            selected += refine(layer, old, *objective(m, x, y, task)) < 1.
    elapsed = process_time() - start
    with torch.no_grad():
        m.eval()
        if task == 'code':
            val = sum(len(x)*code.loss(m, x).item() for x in code.valid.split(32))/len(code.valid)
            acc = ''
        else:
            x, y = study.make_data(task, seed, 128, 1000)
            pred = m(x)
            val = study.criterion(pred, y, task).item()
            if task.startswith('copy_lm'):
                acc = (pred.argmax(-1) == y).float().mean().item()
            else:
                acc = study.tasks.metrics(pred, y, task)['payload_accuracy']
    result = (task, seed, order, sum(losses)/steps, sum(losses[-tail:])/tail, val, acc, selected)
    return (*result, elapsed) if timing else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('toy', 'code', 'repeat', 'timing', 'code-timing'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    _library()
    if args.study == 'code-timing':
        tasks, seeds = ('code',), code.SEEDS[:3]
        orders = ('witness', 'soft', 'soft_margin', 'path')
    elif args.study == 'timing':
        tasks, seeds = TASKS, SEEDS[:3]
        orders = ('witness', 'shift', 'soft', 'soft_margin', 'path')
    elif args.study == 'toy':
        tasks, seeds = TASKS, (*SEEDS, *REPLICATION)
        orders = ('path',)
    elif args.study == 'code':
        tasks, seeds = ('code',), code.SEEDS
        orders = ('path', 'path:unit', 'witness:unit', 'soft:unit', 'soft_margin:unit',
                  'witness:off', 'witness:stop', 'witness:decay', 'shift:split', 'witness:split',
                  'soft:split', 'soft_margin:split')
    else:
        tasks, seeds = ('code',), range(19321, 19337)
        orders = ('path', 'path:unit', 'witness:unit', 'soft:unit', 'soft_margin:unit',
                  'witness', 'soft', 'soft_margin')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    columns = 'task seed order train tail validation accuracy shortened'.split()
    if args.study in ('timing', 'code-timing'):
        columns.append('cpu_seconds')
        jobs = [(t, s, orders[(s+i) % len(orders)], True) for s in seeds
                for t in tasks for i in range(len(orders))]
    else:
        jobs = [(t, s, o) for s in seeds for t in tasks for o in orders]
    writer.writerow(columns)
    with get_context('fork' if sys.platform == 'linux' else 'spawn').Pool(
            args.workers, initializer=code.setup if tasks == ('code',) else None) as pool:
        for row in pool.imap(train, jobs):
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
