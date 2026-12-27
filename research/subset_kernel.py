"""Random QKV credit cost, one stream, hard cache already available."""
import csv
import os
from statistics import median
import sys
from time import process_time_ns

import numpy as np
import torch

from complete_training import soft_carrier
from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import witness_credit_numpy
from conv_rosa_transformer.subset import _scores


def run(n, b):
    rng = np.random.default_rng(19681+n*100+b)
    q, k, v, grad = rng.normal(size=(4, 1, 1, n, b))
    e = np.ones((1, b))
    _, cache, _ = training_forward_numpy(q, k, v, e*0., e, credit_order="first",
                                         credit_to_logit="identity")
    tensors = [torch.tensor(x, dtype=torch.float32, requires_grad=True) for x in (q, k, v)]
    adj = torch.tensor(grad, dtype=torch.float32)
    methods = [lambda: _scores(cache, grad),
               lambda: witness_credit_numpy(cache, grad),
               lambda: torch.autograd.grad(soft_carrier(*tensors), tensors, adj)]
    times = [[], [], []]
    for f in methods:
        f()
    for i in range(5):
        for j in range(3):
            index = (i+j) % 3
            start = process_time_ns()
            methods[index]()
            times[index].append((process_time_ns()-start)*1e-6)
    return n, b, *(median(t) for t in times)


if __name__ == '__main__':
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('length bits subset_ms witness_ms soft_ms'.split())
    for n in (64, 256, 1024, 2048):
        for b in (1, 2, 4, 8, 16, 32, 64):
            writer.writerow(run(n, b))
            sys.stdout.flush()
