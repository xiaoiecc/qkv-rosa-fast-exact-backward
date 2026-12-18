"""Paired hard-forward CPU experiments. See docs/subset.md."""
import argparse
import csv
from multiprocessing import get_context
import os
import sys
from time import process_time

import torch

import benchmark_path as base
from benchmark_shift import TASKS, SEEDS, REPLICATION
import complete_training as study
from conv_rosa_transformer.rosa_core import _library
from conv_rosa_transformer.subset import SubsetQKVRosa, SubsetStep


CONTROL = ('subset', 'witness', 'soft', 'soft_margin', 'path')
UNIT = ('subset', 'witness:unit', 'soft:unit', 'soft_margin:unit')


def build(task, seed):
    torch.manual_seed(seed)
    if task == 'code':
        model = base.code.RosaTransformer(256, channels=32, n_layers=2, n_bits=8,
                                          max_seq_len=64, tie_qk=True, rosa_factory=SubsetQKVRosa)
    else:
        study.CONFIGS['subset'] = (SubsetQKVRosa, {})
        model = study.make_model(task, 'subset')
    step = SubsetStep(model)
    lr = .003 if task == 'code' else .005 if task.startswith('copy_lm') else .017
    return model, step, torch.optim.AdamW(step.other_parameters(model), lr=lr)


def train(job):
    task, seed, order, timing = job
    if order in CONTROL[1:] or order in UNIT[1:]:
        r = base.train((task, seed, order, True))
        return r[:7] + (r[-1],) if timing else r[:7]
    model, step, opt = build(task, seed)
    if order == 'subset:adam':
        opt = torch.optim.AdamW(model.parameters(), lr=opt.param_groups[0]['lr'])
    steps, tail = (512, 32) if task == 'code' else (240, 15)
    data = list(base.batches(task, seed, steps))
    losses = []
    start = process_time()
    for x, y in data:
        opt.zero_grad(set_to_none=True)
        step.zero_grad(set_to_none=True)
        loss = base.criterion(model, x, y, task)
        losses.append(loss.item())
        loss.backward()
        opt.step()
        if order == 'subset:no_conflict':
            for layer, _ in step._layers:
                layer._record['risk'].zero_()
        if order != 'subset:adam':
            step.step()
    elapsed = process_time()-start
    with torch.no_grad():
        model.eval()
        if task == 'code':
            code = base.code
            val = sum(len(x)*code.loss(model, x).item() for x in code.valid.split(32))/len(code.valid)
            acc = ''
        else:
            x, y = study.make_data(task, seed, 128, 1000)
            pred = model(x)
            val = study.criterion(pred, y, task).item()
            if task.startswith('copy_lm'):
                acc = (pred.argmax(-1) == y).float().mean().item()
            else:
                acc = study.tasks.metrics(pred, y, task)['payload_accuracy']
    r = (task, seed, order, sum(losses)/steps, sum(losses[-tail:])/tail, val, acc)
    return (*r, elapsed) if timing else r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('toy', 'code', 'unit', 'code-unit', 'timing', 'code-timing',
                                         'ablate', 'code-ablate'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    _library()
    is_code = args.study.startswith('code')
    timing = args.study.endswith('timing')
    tasks = ('code',) if is_code else TASKS
    if timing:
        seeds, methods = (range(19321, 19324) if is_code else SEEDS[:3]), CONTROL
    elif args.study.endswith('ablate'):
        seeds = range(19601, 19609)
        methods = ('subset:adam', 'subset:no_conflict') if is_code else ('subset:adam',)
    elif args.study.endswith('unit'):
        seeds, methods = range(19601, 19609), UNIT
    else:
        seeds = range(19321, 19337) if is_code else (*SEEDS, *REPLICATION)
        methods = ('subset',)
    jobs = [(t, s, methods[(s+i) % len(methods)], timing)
            for s in seeds for t in tasks for i in range(len(methods))]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('task seed order train tail validation accuracy'.split()
                    + (['cpu_seconds'] if timing else []))
    with get_context('fork' if sys.platform == 'linux' else 'spawn').Pool(
            args.workers, initializer=base.code.setup if is_code else None) as pool:
        for row in pool.imap(train, jobs):
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
