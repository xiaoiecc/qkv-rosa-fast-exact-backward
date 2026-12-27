"""Interleave complete training steps with the same minibatches, after warm-up."""
import argparse
import csv
import ctypes
import importlib.util
import os
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import torch

from benchmark_reach import TASKS, bench

METHODS = ('subset', 'soft:unit', 'soft_margin:unit', 'witness:unit', 'soft', 'soft_margin', 'sort')
BLOCK = 8


def previous_version(source, library):
    spec = importlib.util.spec_from_file_location("conv_rosa_transformer._previous_subset", source)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    handle = ctypes.CDLL(library)
    old._library = lambda: handle
    return old


def build(task, seed, name, old):
    if name == 'sort':
        with patch.multiple(bench, SubsetQKVRosa=old.SubsetQKVRosa, SubsetStep=old.SubsetStep):
            return bench.build(task, seed)
    if name == 'subset':
        return bench.build(task, seed)
    m, opt = bench.base.make_model(task, seed, name)
    return m, None, opt


def run(task, seed, old):
    models = {name: build(task, seed, name, old) for name in METHODS}
    batches = iter(bench.base.batches(task, seed, (1+len(METHODS))*BLOCK))
    for block in range(-1, len(METHODS)):
        data = [next(batches) for _ in range(BLOCK)]
        for i in range(len(METHODS)):
            name = METHODS[(i+block) % len(METHODS)]
            model, step, opt = models[name]
            total = 0.
            start = perf_counter_ns()
            cpu = process_time_ns()
            for x, y in data:
                opt.zero_grad(set_to_none=True)
                if step is not None:
                    step.zero_grad(set_to_none=True)
                loss = bench.base.criterion(model, x, y, task)
                total += loss.item()
                loss.backward()
                opt.step()
                if step is not None:
                    step.step()
            cpu = process_time_ns()-cpu
            wall = perf_counter_ns()-start
            if block >= 0:
                yield task, seed, name, block, total/BLOCK, cpu/1e6/BLOCK, wall/1e6/BLOCK


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_python")
    parser.add_argument("previous_library")
    parser.add_argument("--seeds", type=int, default=3, help="consecutive seeds from 19817")
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    bench._library()
    bench.base.code.setup()
    previous = previous_version(args.previous_python, args.previous_library)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('task seed order block loss cpu_ms wall_ms'.split())
    for seed in range(19817, 19817+args.seeds):
        for task in TASKS:
            for row in run(task, seed, previous):
                writer.writerow(row)
                sys.stdout.flush()
