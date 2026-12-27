"""Replay hard training while testing a hypothetical eight-symbol cutoff."""
import csv
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import complete_training as study
from conv_rosa_transformer import rosa_layer


def replay(check, task, seed):
    original = rosa_layer._rank_credit
    count = np.zeros(6, dtype=np.int32)
    step = 0

    def observe(c, g):
        nonlocal step
        step += 1
        if step >= 238:
            batch, groups, n, b = c.q_logits.shape
            arrays = c.q, c.k, c.v_bits, c.emb1, np.ascontiguousarray(g, dtype=np.float64)
            assert all(a.flags.c_contiguous for a in arrays)
            assert [a.dtype for a in arrays] == [np.uint64, np.uint64, np.uint8, np.float64, np.float64]
            assert n == 31 and b == int(task[-1])
            rc = check(*(a.ctypes.data for a in arrays), batch*groups, groups, n, b, count.ctypes.data)
            if rc:
                raise ValueError('unsupported sequence shape')
        return original(c, g)

    data = [study.make_data(task, seed, 6, i) for i in range(240)]
    valid = study.make_data(task, seed, 128, 1000)
    with patch.object(rosa_layer, '_rank_credit', observe):
        result = study.train(task, seed, 'rank', data, valid)
    assert step == 240
    return [task, seed, result[1], *count]


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / 'fixed_depth.so'
        subprocess.run([os.getenv('CXX', 'c++'), '-O3', '-std=c++17', '-fPIC', '-shared',
                        Path(__file__).with_suffix('.cpp'), '-o', lib], check=True)
        check = C.CDLL(str(lib)).check_rows
        check.argtypes = [C.c_void_p]*5 + [C.c_int]*4 + [C.c_void_p]
        check.restype = C.c_int
        out = csv.writer(sys.stdout, lineterminator='\n')
        out.writerow(['task', 'seed', 'last15', 'rows', 'two_candidates', 'base', 'single',
                      'pair_only', 'pair_only_score'])
        for task in ('copy_lm8', 'copy_lm4'):
            for seed in (1401, 1501, 1502, 1503):
                out.writerow(replay(check, task, seed))
                sys.stdout.flush()
