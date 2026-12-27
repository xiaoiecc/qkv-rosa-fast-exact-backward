"""Compare complete mixed finite differences against independent native sweeps.

Run from the repository root with python -m benchmarks.complete_pairs.
--replay-through bounds only the time-consuming all-anchor reference.
"""
import argparse
import csv
import sys
import time
from statistics import median

import numpy as np

from conv_rosa_transformer.native_training import training_forward_numpy, training_backward_numpy
from conv_rosa_transformer.perturbation import perturbation_numpy, complete_backward_numpy


def replay(z, g, embeddings, direction, d):
    """All columns by editing Q/K and evaluating the previous complete first rule.

    V columns are determined by symmetry and the zero V/V block. Process many
    anchors in a native batch, so this is not a Python loop over forward calls.
    """
    n, b = g.shape[-2:]
    m = n*b
    out = np.zeros_like(d).reshape(-1)
    for start in range(0, 2*m, 64):
        cols = np.arange(start, min(2*m, start+64))
        inputs = np.tile(z.reshape(1, -1), (len(cols), 1))
        inputs[np.arange(len(cols)), cols] *= -1
        pack = inputs.reshape(len(cols), 3, 1, n, b).transpose(1, 0, 2, 3, 4)
        _, cache, _ = training_forward_numpy(*pack, *embeddings, credit_order="first",
                                             credit_to_logit="identity")
        raw = training_backward_numpy(cache, np.broadcast_to(g, pack.shape[1:]))
        changed = np.stack(raw[:3], axis=1).reshape(inputs.shape)
        changed[inputs > 0] *= -1.
        diff = changed - d.ravel()
        diff[np.arange(len(cols)), cols] = 0.
        out[cols] = (diff * direction.ravel()).sum(axis=1)
        out[2*m:] += (diff[:, 2*m:] * direction.ravel()[cols, None]).sum(axis=0)
    return out.reshape(d.shape)


def measure(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = fn()
        times.append((time.perf_counter_ns() - start)*1.e-6)
    return median(times), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 4096])
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 64])
    parser.add_argument("--replay-through", type=int, default=128)
    parser.add_argument("--replay-bits", type=int, default=16)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("seed n b old_first_ms old_selected_ms raw_d_ms raw_d_Hp_ms train_all_ms joint_ms replay_ms max_error interaction_rows".split())
    for n in args.lengths:
        for b in args.widths:
            rng = np.random.default_rng([args.seed, n, b])
            z = rng.normal(size=(3, 1, 1, n, b))
            g = rng.normal(size=z.shape[1:])
            e = rng.normal(size=(2, 1, b))
            p = rng.normal(size=(1, 1, 3, n, b))
            _, cache, _ = training_forward_numpy(*z, *e, credit_order='first', credit_to_logit='identity')
            _, selected, _ = training_forward_numpy(*z, *e)
            _, train, _ = training_forward_numpy(*z, *e, credit_order='first')
            funcs = [lambda: training_backward_numpy(cache, g),
                     lambda: training_backward_numpy(selected, g),
                     lambda: perturbation_numpy(cache, g),
                     lambda: perturbation_numpy(cache, g, p),
                     lambda: complete_backward_numpy(train, g),
                     lambda: complete_backward_numpy(train, g, moment_weight=1.)]
            refs = [fn() for fn in funcs]
            d, hp, stats = refs[3]
            expected = np.stack(refs[0][:3], axis=2)
            expected[z.transpose(1, 2, 0, 3, 4) > 0] *= -1.
            np.testing.assert_allclose(d, expected, atol=3e-10)
            np.testing.assert_array_equal(d, refs[2][0])
            timings = [[] for _ in funcs]
            for _ in range(args.repeats):
                for i in rng.permutation(len(funcs)):
                    timings[i].append(measure(funcs[i], 1)[0])
            replay_ms = error = ""
            if n <= args.replay_through and b <= args.replay_bits:
                replay_ms, oracle = measure(lambda: replay(z, g, e, p, d), 1)
                error = float(np.max(np.abs(hp-oracle)))
                np.testing.assert_allclose(hp, oracle, atol=1e-8)
            writer.writerow([args.seed, n, b, *[round(median(ts), 6) for ts in timings],
                             replay_ms, error, stats["nonzero_pair_rows"]])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
