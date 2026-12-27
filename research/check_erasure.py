"""Differential stress check against the supplied previous package. See docs/winner-horizon.md."""
import numpy as np

from previous import perturbation as reference
from previous.native_training import training_forward_numpy as previous_forward
from conv_rosa_transformer import perturbation as current
from conv_rosa_transformer.native_training import training_forward_numpy


def case(seed, repeated=False):
    rng = np.random.default_rng(seed)
    b = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 19, 20, 32, 48, 64]))
    n = int(rng.integers(3, min(380, 1500//b)))
    mode = seed % 7
    if mode in (1, 4, 5, 6):
        n = min(n, max(8, 250//b))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(size=(3, 1, 1, n, b))
    q, k = z[:2, 0, 0]
    if mode == 1:
        q[1:] = k[:-1]
        q[::3, 0] *= -1
    elif mode == 2:
        z[:2, ..., 1:] = 0
    elif mode == 3:
        z[:2] = rng.integers(-1, 2, size=z[:2].shape)
    elif mode == 4:
        k[:] = k[np.arange(n) % min(5, n)]
        q[1:] = k[:-1]
        q[::6, -1] *= -1
    elif mode == 5:
        q[1:] = k[:-1]
        q[-1, -2:] *= -1
    elif mode == 6:
        z[:2] = rng.uniform(size=z[:2].shape) - .91
    if repeated:
        # Long competing runs with different physical V addresses. Include
        # isolated exceptions in both the route and the payload classes.
        period = rng.integers(1, min(n, 8))
        k[:] = k[np.arange(n) % period]
        q[1:] = k[:-1]
        v = z[2, 0, 0]
        v[:] = v[np.arange(n) % (period if seed % 2 else 1)]
        for _ in range(seed % 4):
            u = rng.integers(3)
            z[u, 0, 0, rng.integers(n), rng.integers(b)] *= -1
    g = rng.normal(size=z.shape[1:])
    g[:, :, :max(0, n-14)] = 0
    p = rng.normal(size=(1, 1, 3, n, b))
    e = rng.normal(size=(2, 1, b))
    if seed % 3 == 0:
        g, e = np.round(g), np.round(e)

    def results(api, forward):
        cache = forward(*z, *e, credit_order='first', credit_to_logit='identity')[1]
        yield api.perturbation_numpy(cache, g, p)
        yield api._rank_credit(cache, g)
        yield api.complete_backward_numpy(cache, g, trust_diagonal=.15)
        yield api.perturbation_numpy(cache, g)

    old = results(reference, previous_forward)
    new = results(current, training_forward_numpy)
    for i, (a, c) in enumerate(zip(old, new)):
        label = f'seed={seed}, repeated={repeated}, n={n}, b={b}, mode={mode}, call={i}'
        assert len(a) == len(c), label
        assert a[-1]['nonzero_pair_rows'] == c[-1]['nonzero_pair_rows'], label
        for x, y in zip(a[:-1], c[:-1]):
            if x is None and y is None:
                continue
            np.testing.assert_allclose(x, y, atol=3e-10, rtol=2e-10, equal_nan=False, err_msg=label)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeated', action='store_true')
    args = parser.parse_args()
    for seed in range(1800):
        case(seed, args.repeated)
        if seed % 100 == 99:
            print(f'Checked {seed+1} streams', flush=True)
