"""Try to break row-scale invariance throughout paired training trajectories."""
import csv
import sys

import torch

from benchmark_subset import TASKS, base, build


@torch.no_grad()
def rescale(step, gen):
    for _, projections in step._layers:
        for p in projections:
            exponent = torch.randint(-60, 61, (p.out_features,), generator=gen)
            scale = torch.exp2(exponent.to(p.weight))
            p.weight.mul_(scale[:, None])
            if p.bias is not None:
                p.bias.mul_(scale)


def run(task, seed):
    pair = [build(task, seed) for _ in range(2)]
    gen = torch.Generator().manual_seed(seed*17)
    steps = 512 if task == 'code' else 240
    maximum = 0.
    mismatch = 0
    for x, y in base.batches(task, seed, steps):
        rescale(pair[1][1], gen)
        preds = []
        for model, step, opt in pair:
            step.zero_grad()
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            preds.append(pred.detach())
            base.study.criterion(pred, y, 'copy_lm8' if task == 'code' else task).backward()
            opt.step()
            step.step()
        mismatch += int(not torch.equal(*preds))
        with torch.no_grad():
            for a, b in zip(pair[0][0].parameters(), pair[1][0].parameters()):
                maximum = max(maximum, (a-b).abs().max().item())
    return task, seed, steps, mismatch, maximum


if __name__ == '__main__':
    torch.set_num_threads(1)
    base.code.setup()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('task seed steps unequal_outputs max_parameter_difference'.split())
    for name in (*TASKS, 'code'):
        writer.writerow(run(name, 19631))
        sys.stdout.flush()
