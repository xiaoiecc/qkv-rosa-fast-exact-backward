"""Next-byte prediction on held-out C++ files from the parent revision."""
import argparse
import csv
from functools import partial
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch.nn import functional as F
from benchmark_shift import ORDERS
from complete_training import CONFIGS
from conv_rosa_transformer.rosa_transformer import RosaTransformer
from conv_rosa_transformer.rosa_core import _library

REVISION = '639c3cfc2475124b89bbde25107fbba40ca3b012'
ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(19301, 19309)
LEN, BATCH, STEPS = 64, 4, 512


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def windows(directory, suffix):
    # Distinct source files, no train/test split within a common file.
    names = git('ls-tree', '-r', '--name-only', REVISION, directory).decode().splitlines()
    pieces = []
    for name in names:
        if not name.endswith(suffix):
            continue
        data = torch.frombuffer(bytearray(git('show', REVISION+':'+name)), dtype=torch.uint8)
        if data.numel() > LEN:
            pieces.append(data.unfold(0, LEN+1, LEN))
    return torch.cat(pieces).long()


def setup():
    global train, valid
    torch.set_num_threads(1)
    train = windows('conv_rosa_transformer/csrc', '.h')
    valid = windows('tests/cpp', '.cpp')


def loss(model, batch):
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())


def run(job):
    seed, name = job
    torch.manual_seed(seed)
    layer, cfg = CONFIGS[name]
    model = RosaTransformer(256, channels=32, n_layers=2, n_bits=8, max_seq_len=LEN,
                            tie_qk=True, rosa_factory=partial(layer, **cfg))
    count = sum(p.numel() for p in model.parameters())
    optim = torch.optim.AdamW(model.parameters(), lr=.003)
    ids = torch.randint(len(train), (STEPS, BATCH), generator=torch.Generator().manual_seed(seed+10000))
    losses = []
    for index in ids:
        optim.zero_grad(set_to_none=True)
        value = loss(model, train[index])
        losses.append(value.item())
        value.backward()
        optim.step()
    with torch.no_grad():
        model.eval()
        test = sum(len(x)*loss(model, x).item() for x in valid.split(32))/len(valid)
    return [seed, name, count, len(train), len(valid), sum(losses)/STEPS,
            sum(losses[-32:])/32, test]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    os.environ['ROSA_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    _library()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['seed', 'order', 'parameters', 'train_blocks', 'test_blocks',
                     'train', 'last32', 'validation'])
    jobs = [(s, m) for s in SEEDS for m in ORDERS]
    with get_context('spawn' if sys.platform != 'linux' else 'fork').Pool(
            args.workers, initializer=setup) as pool:
        for row in pool.imap_unordered(run, jobs):
            writer.writerow(row)
            sys.stdout.flush()
