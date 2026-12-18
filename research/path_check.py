"""Check the sign gauge and the two endpoint derivative identities on real code batches."""
import csv
import os
import sys

import torch
import torch.nn.functional as F

from benchmark_path import batches, code, criterion, make_model
from conv_rosa_transformer.projection_path import projection_path
from path_integral import mean_loss
from path_training import layer_of, objective, projections, snapshot


@torch.no_grad()
def initial_state(model, x):
    signs = []
    h = model.tok_emb(x)+model.pos_emb(torch.arange(x.size(1)))
    for block in model.blocks:
        f = block.norm1(h)
        signs.extend(p(f) > 0 for p in projections(block.rosa))
        h = block(h)
    return torch.stack(signs), model.lm_head(model.norm_f(h))


def check(seed):
    x, y = next(batches('code', seed, 1))
    m, opt = make_model('code', seed, 'witness')
    other, _ = make_model('code', seed, 'witness:unit')
    orig, logits = initial_state(m, x)
    unit, scaled = initial_state(other, x)
    layer = layer_of(m)
    old = snapshot(layer)
    criterion(m, x, y, 'code').backward()
    opt.step()
    f, row_loss = objective(m, x, y, 'code')
    new = snapshot(layer)

    # Both variables contain the unique affine parameters. Stack the
    # same Q/K tensors twice to test the pullback through weight tying.
    def project(params):
        return torch.stack([F.linear(f.double(), params[p.weight], params[p.bias])
                            for p in projections(layer)])

    first, second = [{key: v.double().requires_grad_() for key, v in params.items()}
                     for params in (old, new)]
    a, b = project(first), project(second)

    def scores(sign, ids):
        u = torch.where(sign == 0, layer.emb0.flatten(), layer.emb1.flatten()*sign)
        return row_loss(u, ids).double()/x.numel()

    def hard(z):
        path = projection_path(z.detach().sign().float(), z.detach().sign().float(), layer.n_bits)
        return float(scores(path.signs, path.row).detach().sum())

    integral = mean_loss(a, b, layer.n_bits, scores)
    params = (*first.values(), *second.values())
    grads = torch.autograd.grad(integral, params)
    def directional(side):
        return sum(float((g*(second[p]-first[p]).detach()).sum()) for g, p in zip(side, first))

    start, end = hard(a), hard(b)
    value = integral.item()
    err0 = abs(directional(grads[:len(first)]) - (value-start))
    err1 = abs(directional(grads[len(first):]) - (end-value))
    return [seed, orig.numel(), int((orig != unit).sum()), (logits-scaled).abs().max().item(),
            start, value, end, err0, err1]


if __name__ == '__main__':
    os.environ['ROSA_NUM_THREADS'] = '1'
    code.setup()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('seed bits sign_changes max_logit_diff initial integral final err0 err1'.split())
    for s in (*code.SEEDS, *range(19321, 19337)):
        writer.writerow(check(s))
