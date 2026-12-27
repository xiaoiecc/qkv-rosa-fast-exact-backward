"""Paired CPU runs for the rank-free Subset step. See docs/subset.md."""
import argparse
import csv
from multiprocessing import get_context
import os
import sys

import torch

import benchmark_subset as bench
import subset_rounding as rounding
from conv_rosa_transformer import subset

TASKS = (*bench.TASKS, 'code')
SEEDS = range(19801, 19817)
CONTROLS = ('soft:unit', 'soft_margin:unit', 'witness:unit', 'subset', 'soft', 'soft_margin')
HEADER = 'task seed order train tail validation accuracy cpu_seconds'
ROUNDING = 'task seed steps first_changed unequal first_step_gap train scaled_train validation scaled_validation'


def jobs(study):
    if study == 'rounding':
        return [(t, s) for s in range(19601, 19609) for t in TASKS]
    orders = CONTROLS if study == 'previous' else ('subset',)
    return [(t, s, orders[(s+i) % len(orders)], True)
            for s in SEEDS for t in TASKS for i in range(len(orders))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('current', 'previous', 'rounding'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    current = hasattr(subset, '_reach')
    if current != (args.study != 'previous'):
        parser.error("run previous under the parent checkout, current and rounding under the new one")
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    bench._library()
    rounded = args.study == 'rounding'
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow((ROUNDING if rounded else HEADER).split())
    with get_context('fork' if sys.platform == 'linux' else 'spawn').Pool(
            args.workers, initializer=bench.base.code.setup) as pool:
        for result in pool.imap(rounding.run if rounded else bench.train, jobs(args.study)):
            if args.study == 'previous' and result[2] == 'subset':
                result = (*result[:2], 'sort', *result[3:])
            writer.writerow(result)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
