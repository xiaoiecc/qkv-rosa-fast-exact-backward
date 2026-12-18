"""Counterfactuals along ordinary Witness training. The optimizer never sees probe scores."""
import argparse
import csv
from multiprocessing import get_context
import os
import sys

import torch

from benchmark_path import batches, code, criterion, make_model, TASKS
from conv_rosa_transformer.projection_path import projection_path
from conv_rosa_transformer.rosa_core import _library
from path_training import accept, endpoints, layer_of, objective, row_steps, snapshot


FIELDS = ('flips crossings refreshed records jumps wrong false_gain regret proposed_gain '
          'linear_excess scalar_gain scalar_next row_gain row_next better worse mean_change max_error').split()


@torch.no_grad()
def diagnostic(m, x, y, task, old, next_x, next_y):
    layer = layer_of(m)
    f, loss = objective(m, x, y, task)
    a, b = endpoints(layer, f, old)
    path = projection_path(a, b, layer.n_bits)
    stats = [path.flips, path.crossings, path.refreshed, len(path.row)-path.base]
    if path.base == len(path.row):
        return stats + [0]*(len(FIELDS)-len(stats))
    u = path.values(layer.emb0, layer.emb1)
    # Use the same post-update inputs, embeddings and tail in both estimates.
    with torch.enable_grad():
        base = u[:path.base].detach().requires_grad_()
        grad, = torch.autograd.grad(loss(base, path.row[:path.base]).sum(), base)
    lin = (grad[path.row]*(u-u[path.row])).sum(-1)
    exact = path.profile(loss(u, path.row))
    approx = path.profile(lin)
    jump = exact.delta.diff()
    pred = approx.delta.diff()
    i, j = exact.minimum_index(), approx.minimum_index()
    scale = y.shape[0] if task.startswith('retrieval') else y.shape[0]*y.shape[1]
    expected = float(exact.delta[-1]-exact.delta[i])/scale
    extra = float(exact.delta[j]-exact.delta[i])/scale
    step = exact.step()
    proposed = snapshot(layer)
    before = criterion(m, x, y, task).item()
    future = criterion(m, next_x, next_y, task).item()

    def gain(steps):
        accept(layer, old, steps)
        try:
            return (before-criterion(m, x, y, task).item(),
                    future-criterion(m, next_x, next_y, task).item())
        finally:
            for p, value in proposed.items():
                p.copy_(value)

    rows = row_steps(a, b, step)
    scalar, scalar_next = gain(torch.full_like(rows, step))
    actual, row_next = gain(rows)
    return stats + [int((jump != 0).sum()), int((jump*pred < 0).sum()),
                    int(((jump > 0) & (pred < 0)).sum()), int(extra*scale > 1e-7),
                    expected, extra, scalar, scalar_next, actual, row_next,
                    int(row_next > 0), int(row_next < 0), float(exact.mean_change())/scale,
                    max(abs(scalar-expected), abs(actual-expected))]


def run(job):
    task, seed = job
    m, opt = make_model(task, seed, 'witness')
    data = list(batches(task, seed, 241))
    records = []
    for step, ((x, y), (x1, y1)) in enumerate(zip(data, data[1:]), 1):
        opt.zero_grad(set_to_none=True)
        criterion(m, x, y, task).backward()
        old = snapshot(layer_of(m))
        opt.step()
        if step <= 8 or step % 4 == 0:
            records.append(diagnostic(m, x, y, task, old, x1, y1))
    return [task, seed, len(records), *[sum(col) for col in zip(*records)][:-1],
            max(row[-1] for row in records)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    _library()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['task', 'seed', 'checkpoints', *FIELDS])
    with get_context('fork' if sys.platform == 'linux' else 'spawn').Pool(
            args.workers, initializer=code.setup) as pool:
        for row in pool.imap(run, [(t, s) for s in range(19401, 19409) for t in TASKS+('code',)]):
            writer.writerow(row)
            sys.stdout.flush()
