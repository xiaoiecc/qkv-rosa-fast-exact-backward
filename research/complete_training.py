"""Paired CPU learning check. Run with PYTHONPATH=. python research/complete_training.py.

The soft reference follows wjie98/rosa_soft docs/DESIGN.md (ef7473f).
It is a formula comparison using PyTorch autograd, not a CUDA benchmark.
"""
import argparse
import csv
import math
import sys
import time
from functools import partial

import torch
from torch.nn.functional import pad

import training_round_tasks as tasks
from conv_rosa_transformer.rosa_layer import NBitQKVRosa
from conv_rosa_transformer.rank_layer import RankQKVRosa, ShiftQKVRosa, WitnessQKVRosa


def soft_carrier(q, k, v, width=1.):
    """Hard signs and softsign backward, all causal alignments, no dropout."""
    n, b = q.shape[-2:]

    def sign(x):
        smooth = x/(1+width*x.abs())
        return (x > 0).to(x.dtype)*2 - 1 + (smooth - smooth.detach())

    x = sign(q[..., 1:, :])
    y = sign(k[..., :-1, :])
    value = sign(v[..., 1:, :])
    gate = (1.5*((x @ y.transpose(-1, -2))/b - 1)).exp()
    states = []
    for row in gate.unbind(-2):
        states.append(row if not states else row*(1+pad(states[-1][..., :-1], (1, 0))))
    suffix = torch.stack(states, -2)
    weight = ((math.sqrt(2)+1)*((1+suffix).sqrt()-1)).exp().tril()
    null = math.exp(.5)*torch.arange(1, n, dtype=q.dtype, device=q.device)[:, None]
    return pad((weight @ value)/(null + weight.sum(-1, keepdim=True)), (0, 0, 1, 0))


class SoftReference(NBitQKVRosa):
    """Keep the common hard forward and its embedding adjoints."""
    width = 1.

    def _hard_rosa_from_qkv(self, q, k, v):
        hard = super()._hard_rosa_from_qkv(q.detach(), k.detach(), v.detach())
        if not torch.is_grad_enabled() or q.size(1) < 2:
            return hard
        batch, n, c = q.shape

        def pack(x):
            return x.reshape(batch, n, self.groups, self.n_bits).transpose(1, 2)

        signal = soft_carrier(pack(q), pack(k), pack(v), self.width).transpose(1, 2).reshape(batch, n, c)
        return hard + self.emb1.detach()*(signal - signal.detach())


class NarrowSoft(SoftReference):
    width = 4.


CONFIGS = {
    "rank": (RankQKVRosa, {}),
    "shift": (ShiftQKVRosa, {}),
    "witness": (WitnessQKVRosa, {}),
    "first": (NBitQKVRosa, dict(credit_order="first")),
    "second": (NBitQKVRosa, dict(credit_order="second")),
    "soft": (SoftReference, dict(credit_order="first")),
    "soft_margin": (NarrowSoft, dict(credit_order="first")),
    "first_margin": (NBitQKVRosa, dict(credit_order="first", credit_to_logit="margin")),
    "second_margin": (NBitQKVRosa, dict(credit_order="second", credit_to_logit="margin", trust_diagonal=0.)),
    "joint": (NBitQKVRosa, dict(credit_order="full_second", credit_to_logit="margin",
                               trust_diagonal=0., moment_weight=1.)),
    "full_second": (NBitQKVRosa, dict(credit_order="full_second", credit_to_logit="margin", trust_diagonal=0.)),
}


def make_data(task, seed, batch, split):
    if task.startswith("copy_lm"):
        gen = torch.Generator().manual_seed(seed + split*10007)
        sequence = torch.randint(16, (batch, 8), generator=gen).repeat(1, 4)
        return sequence[:, :-1], sequence[:, 1:]
    return tasks.make_data(seed, task, batch, split, queries=16)


def make_model(task, order):
    layer, config = CONFIGS[order]
    if not task.startswith("copy_lm"):
        return tasks.make_model(layer, config, task)
    from conv_rosa_transformer import rosa_transformer

    return rosa_transformer.RosaTransformer(16, channels=16, n_layers=1, n_bits=int(task[-1]),
                                            max_seq_len=32, tie_qk=False,
                                            rosa_factory=partial(layer, **config))


def criterion(pred, target, task):
    if task.startswith("copy_lm"):
        return torch.nn.functional.cross_entropy(pred.flatten(0, 1), target.flatten())
    return tasks.loss_value(pred, target, task)


def train(task, seed, order, data, valid, checkpoint=None):
    torch.manual_seed(seed)
    model = make_model(task, order)
    opt = torch.optim.AdamW(model.parameters(), lr=.005 if task.startswith("copy_lm") else .017)
    losses = []
    start = time.perf_counter()
    for x, y in data:
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(x), y, task)
        losses.append(loss.detach().item())
        loss.backward()
        opt.step()
        if checkpoint is not None and len(losses) >= 20 and len(losses) % 10 == 0:
            checkpoint(len(losses), sum(losses[-15:])/15, time.perf_counter() - start)
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        pred = model.eval()(valid[0])
        val_loss = criterion(pred, valid[1], task).item()
        if task.startswith("copy_lm"):
            exact = (pred.argmax(-1) == valid[1]).float().mean().item()
        else:
            exact = tasks.metrics(pred, valid[1], task)["payload_accuracy"]
    return [sum(losses)/len(losses), sum(losses[-15:])/15, val_loss, exact, elapsed,
            *[sum(losses[i:i+10])/10 for i in range(0, len(losses), 10)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(601, 621)))
    parser.add_argument("--orders", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--tasks", nargs="+", default=["retrieval", "retrieval_classification",
                                                      "dense_retrieval", "context_recall", "periodic_copy"])
    args = parser.parse_args()
    if args.steps < 20 or args.steps % 10 or args.steps > 1000:
        parser.error("steps must be a multiple of ten between 20 and 1000")
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "seed", "order", "train", "last15", "validation", "accuracy", "seconds",
                     *["step%d" % i for i in range(10, args.steps+1, 10)]])
    for task in args.tasks:
        for seed in args.seeds:
            data = [make_data(task, seed, 6, step) for step in range(args.steps)]
            valid = make_data(task, seed, 128, 1000)
            shift = seed % len(args.orders)
            for order in args.orders[shift:] + args.orders[:shift]:
                values = train(task, seed, order, data, valid)
                writer.writerow([task, seed, order, *[format(v, ".9g") for v in values]])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
