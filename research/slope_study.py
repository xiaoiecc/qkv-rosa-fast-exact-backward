"""Interventions on the sign gradient, using the fixed complete-training tasks.

Run from the repository root with PYTHONPATH=. python research/slope_study.py.
Only the gradients entering Q, K, V projections change. Forward signs, the
selected backward credit, optimizer, embedding adjoints and data stay fixed.
"""
import argparse
import csv
import sys

import torch

import complete_training as ct

TASKS = ("retrieval", "retrieval_classification", "dense_retrieval",
         "context_recall", "periodic_copy", "copy_lm4", "copy_lm8")
FACTORIAL = ("w1", "qk4", "v4", "w4")
CONTROLS = ("quarter", "size", "direction", "shuffle")


def slope(z, width):
    return (1. + width*z.abs()).square().reciprocal()


def projection_gradient(h, adjoint, bias):
    x = h.flatten(0, 1)
    g = adjoint.flatten(0, 1)
    w = g.T @ x
    if bias:
        w = torch.cat((w, g.sum(0)[:, None]), 1)
    return w


def apply_slope(mode, lane, h, z, grad, bias=False, generator=None):
    if mode.startswith("w"):
        return grad*slope(z, float(mode[1:]))
    if mode in ("qk4", "v4"):
        narrow = (lane == "v") == (mode == "v4")
        return grad*slope(z, 4. if narrow else 1.)
    broad = grad*slope(z, 1.)
    if mode == "quarter":
        return .25*broad
    narrow = grad*slope(z, 4.)

    def norm(tensor):
        return projection_gradient(h, tensor, bias).norm()

    if mode == "size":
        source, target = broad, narrow
    elif mode == "direction":
        source, target = narrow, broad
    elif mode == "shuffle":
        # Preserve the ratio histogram separately for each projection output.
        ratio = (slope(z, 4.)/slope(z, 1.)).flatten(0, 1)
        perm = torch.randperm(ratio.size(0), generator=generator)
        source, target = broad*ratio[perm].reshape_as(z), narrow
    else:
        raise ValueError(mode)
    length = norm(source)
    return source*(norm(target)/length) if length > 0 else target


def build(task, seed, rule, mode=None, observe=None):
    torch.manual_seed(seed)
    model = ct.make_model(task, rule)
    layer = model.blocks[0].rosa if task.startswith("copy_lm") else model.rosa
    if rule == "soft":
        # x/(1+0*abs(x)) supplies unit slope with an unchanged hard sign.
        layer.width = 0.
    elif rule == "joint":
        layer.credit_to_logit = "identity"
    else:
        raise ValueError(rule)
    generator = torch.Generator().manual_seed(570001 + seed)

    def install(lane):
        def forward(module, args, output):
            if not output.requires_grad:
                return
            h, z = args[0].detach(), output.detach()

            def backward(grad):
                if observe is not None:
                    observe(lane, h, z, grad)
                return apply_slope(layer.slope_mode, lane, h, z, grad,
                                   module.bias is not None, generator)

            output.register_hook(backward)
        getattr(layer, lane+"_proj").register_forward_hook(forward)

    layer.slope_mode = mode
    for lane in "qkv":
        install(lane)
    return model, layer


def data_for(task, seed, steps=60):
    batches = [ct.make_data(task, seed, 6, step) for step in range(steps)]
    return batches, ct.make_data(task, seed, 128, 1000)


def fit(task, seed, rule, mode, batches, valid):
    model, _ = build(task, seed, rule, mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.005 if task.startswith("copy_lm") else .017)
    losses = []
    for x, y in batches:
        opt.zero_grad(set_to_none=True)
        loss = ct.criterion(model(x), y, task)
        losses.append(loss.detach().item())
        loss.backward()
        opt.step()
    with torch.no_grad():
        validation = ct.criterion(model.eval()(valid[0]), valid[1], task).item()
    return [sum(losses)/len(losses), sum(losses[-15:])/15, validation,
            *[sum(losses[i:i+15])/15 for i in range(0, len(losses), 15)]]


def first_update(task, seed, rule, mode, batch):
    """Compare two real optimizer steps from the same starting state."""
    from conv_rosa_transformer.native_training import training_forward_numpy
    from conv_rosa_transformer.rosa_layer import _native_layout
    model, layer = build(task, seed, rule, mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.005 if task.startswith("copy_lm") else .017)
    x, y = batch
    values = {}

    def capture(name):
        def hook(module, args, output):
            values[name] = output.detach()
        return hook

    projections = [getattr(layer, name+"_proj") for name in "qkv"]
    for name, module in zip("qkv", projections):
        module.register_forward_hook(capture(name))

    def snapshot():
        qs = [values[lane] for lane in "qkv"]
        shape = (*qs[0].shape[:2], layer.groups, layer.n_bits)
        z = [_native_layout(q, *shape) for q in qs]
        emb = [e.detach().reshape(shape[2:]).double().numpy() for e in (layer.emb0, layer.emb1)]
        _, cache, _ = training_forward_numpy(*z, *emb, credit_order="first")
        return torch.stack(qs) > 0, torch.from_numpy(cache.routes.copy())

    loss = ct.criterion(model(x), y, task)
    before = snapshot()
    loss.backward()
    grad = torch.cat([p.grad.flatten() for m in projections for p in m.parameters()])
    opt.step()
    with torch.no_grad():
        after_loss = ct.criterion(model(x), y, task)
        after = snapshot()
    return grad, before, after, after_loss.item()


def probe(task, seed, rule):
    batch = ct.make_data(task, seed, 6, 0)
    (u, before, a, la), (v, other, b, lb) = [
        first_update(task, seed, rule, mode, batch) for mode in ("w1", "w4")]
    assert all(torch.equal(q, k) for q, k in zip(before, other))

    def diff(x, y):
        return (x != y).double().mean().item()

    return [torch.nn.functional.cosine_similarity(u, v, dim=0).item(),
            int(((u*v) < 0).sum()), int(((u != 0) | (v != 0)).sum()),
            diff(before[0], a[0]), diff(before[0], b[0]), diff(a[0], b[0]),
            diff(before[1], a[1]), diff(before[1], b[1]), diff(a[1], b[1]), la, lb]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--rules", nargs="+", choices=["soft", "joint"], default=["soft", "joint"])
    parser.add_argument("--modes", nargs="+", default=FACTORIAL)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(701, 721)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.probe:
        writer.writerow(["task", "seed", "rule", "cos", "reversed", "active", "bits1",
                         "bits4", "bits_diff", "routes1", "routes4", "routes_diff", "loss1", "loss4"])
        for task in args.tasks:
            for seed in args.seeds:
                for rule in args.rules:
                    values = probe(task, seed, rule)
                    writer.writerow([task, seed, rule, *[format(v, ".9g") for v in values]])
        return
    writer.writerow(["task", "seed", "rule", "mode", "train", "last15", "validation",
                     "step15", "step30", "step45", "step60"])
    for task in args.tasks:
        for seed in args.seeds:
            batches, valid = data_for(task, seed)
            for rule in args.rules:
                for mode in args.modes:
                    values = fit(task, seed, rule, mode, batches, valid)
                    writer.writerow([task, seed, rule, mode, *[format(v, ".9g") for v in values]])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
