"""Diagnose a locked test run after training. Oracle addresses are evaluation-only."""
import csv
import sys

import torch

from benchmark_subset import base, build
from conv_rosa_transformer.native_training import training_forward_numpy

TASK = 'retrieval_classification'
SEED = 19805


@torch.no_grad()
def inspect(model, x, y):
    layer = model.rosa

    def pack(proj):
        return proj(x).reshape(len(x), 9, 2, 4).transpose(1, 2).contiguous().double().numpy()

    q, k, v = (pack(proj) for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
    embeddings = [p.double().reshape(2, 4).numpy() for p in (layer.emb0, layer.emb1)]
    hard, cache, _ = training_forward_numpy(q, k, v, *embeddings, credit_order='first')
    routes = torch.from_numpy(cache.routes[:, :, -1].copy()).long()
    desired = ((x[:, :8, :4]*x[:, 8:, :4]).sum(-1)).argmax(-1)
    addresses = torch.arange(len(x)), desired+1
    bits = layer.v_proj(x)[addresses].reshape(-1, 2, 4)
    payload = layer.emb1.reshape(1, 2, 4)*(2*(bits > 0).float()-1)
    original = torch.tensor(hard[:, :, -1], dtype=torch.float32)

    def loss(value):
        logits = model.head(layer.o_proj(value.reshape(-1, 8)))
        return base.study.criterion(logits, y, TASK).item()

    measured = loss(original)
    assert abs(measured-base.criterion(model, x, y, TASK).item()) < 1.e-6
    repaired = [loss(torch.where(torch.arange(2)[None, :, None] == j, payload, original))
                for j in range(2)]
    errors = (routes != desired[:, None]).sum(0).tolist()
    sign = layer.q_proj.weight > 0
    # Compare the second word for query 2 against its true key and key 3.
    query = sign[4:, 2]
    keys = layer.k_proj.weight[4:, :4] > 0
    match = (query[:, None] == keys).all(0)
    return measured, *errors, *repaired, loss(payload), int(match[2]), int(match[3])


def main():
    torch.set_num_threads(1)
    model, step, outer = build(TASK, SEED)
    data = base.study.make_data(TASK, SEED, 128, 1000)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('step real wrong0 wrong1 force0 force1 force_both match2 match3'.split())
    writer.writerow((0, *inspect(model, *data)))
    for index, (x, y) in enumerate(base.batches(TASK, SEED, 240), 1):
        step.zero_grad()
        outer.zero_grad(set_to_none=True)
        base.criterion(model, x, y, TASK).backward()
        outer.step()
        step.step()
        writer.writerow((index, *inspect(model, *data)))
    with torch.no_grad():
        model.rosa.q_proj.weight[5, 2].neg_()
        print('Post-training single coefficient sign change', inspect(model, *data), file=sys.stderr)


if __name__ == '__main__':
    main()
