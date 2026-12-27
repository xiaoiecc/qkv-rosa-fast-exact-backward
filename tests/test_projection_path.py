"""Independent sign replay, finite differences and actual optimizer writeback."""
import itertools
import unittest

import numpy as np
import torch

from conv_rosa_transformer.projection_path import projection_path
from conv_rosa_transformer.rank_layer import WitnessQKVRosa
from conv_rosa_transformer.rosa_transformer import RosaTransformer
from research.path_training import accept, endpoints, objective, row_steps, snapshot
from tests._support import EXHAUSTIVE


def hard(z, bits):
    _, batch, n, c = z.shape
    groups = c//bits
    q, k, v = (z > 0).reshape(3, batch, n, groups, bits).transpose(0, 1, 3, 2, 4)
    out = np.zeros_like(v, dtype=np.int8)
    for i, j in itertools.product(range(batch), range(groups)):
        depth = np.zeros(n, dtype=int)
        for t in range(n):
            depth = (1+np.r_[0, depth[:-1]]) * np.all(q[i, j, t] == k[i, j], axis=-1)
            if t and max(depth[:t]) > 0:
                source = t-np.argmax(depth[:t][::-1])
                out[i, j, t] = v[i, j, source]*2-1
    return out.transpose(0, 2, 1, 3).reshape(-1, c)


def check_path(a, b, bits):
    path = projection_path(a, b, bits)
    z, e = a.double().numpy(), b.double().numpy()
    flip = (z > 0) != (e > 0)
    times = np.unique(np.r_[0., z[flip]/(z[flip]-e[flip]), 1.])
    points = np.r_[0., (times[1:]+times[:-1])/2, 1.]
    state = path.signs[:path.base].numpy().copy()
    last = np.arange(path.base)
    rec = path.base
    for s in points:
        while rec < len(path.time) and path.time[rec] <= s and s != 0.:
            row = path.row[rec].item()
            assert path.prev[rec].item() == last[row]
            assert last[row] < path.base or path.time[last[row]] < path.time[rec]
            assert not np.array_equal(state[row], path.signs[rec].numpy())
            last[row] = rec
            state[row] = path.signs[rec].numpy()
            rec += 1
        np.testing.assert_array_equal(hard(z*(1-s)+s*e, bits), state)
    assert rec == len(path.time)
    assert path.flips == np.count_nonzero(flip)


class ProjectionTests(unittest.TestCase):
    def test_replay(self):
        gen = torch.Generator().manual_seed(121)
        for bits in [1, 2, 3, 4, 8, 16, 32, 64]:
            for trial in range(20 if EXHAUSTIVE else 3):
                a, b = torch.randint(-3, 4, (2, 3, 2, 9, 2*bits), generator=gen).float()
                if trial % 2 == 0:
                    a[1] = a[0]
                    b[1] = b[0]
                if trial % 3 == 0:
                    a[:, 0] = 1.
                check_path(a, b, bits)
        for bits in (1, 2, 4):
            a, b = torch.randint(-2, 3, (2, 3, 1, 67, 2*bits), generator=gen).float()
            a[0, :, 1:] = a[1, :, :-1]
            check_path(a, b, bits)
        a = torch.ones((3, 1, 35, 2))
        b = a.clone()
        b[1, 0, 2:6] = -1.
        b[2, 0, ::3] = -1.
        check_path(a, b, 1)

    def test_joint_integral(self):
        # The only non-null address needs four simultaneous repairs.
        # A further V flip changes its sign. Enumerate every mixed difference.
        a = torch.ones(3, 1, 2, 4)
        a[0, 0, 1] = -1.
        sites = [(0, 0, 1, i) for i in range(4)] + [(2, 0, 1, 0)]
        b = a.clone()
        times = []
        for j, site in enumerate(sites):
            b[site] *= -1-j
            times.append(1./(j+2))
        path = projection_path(a, b, 4)
        curve = path.profile(path.signs[:, 0].double())
        f = []
        for mask in range(32):
            other = a.clone()
            for j, site in enumerate(sites):
                if mask >> j & 1:
                    other[site] *= -1
            f.append(int(hard(other.numpy(), 4)[1, 0]))
        for j in range(5):
            for mask in range(32):
                if mask >> j & 1:
                    f[mask] -= f[mask ^ (1 << j)]
        self.assertEqual(f[-1], -2)
        integral = sum(f[i]*(1-max(t for j, t in enumerate(times) if i >> j & 1))
                       for i in range(1, 32))
        self.assertAlmostEqual(curve.mean_change().item(), integral)
        self.assertEqual(curve.step(), 1.)

    def test_zero_and_ties(self):
        z = torch.ones((3, 1, 3, 2))
        flat = projection_path(z, z, 1)
        curve = flat.profile(torch.zeros(flat.base))
        self.assertEqual((curve.step(), curve.mean_change()), (1., 0.))
        b = z.clone()
        b[2, 0, 1] = 0.
        path = projection_path(z, b, 1)
        self.assertEqual((path.flips, path.crossings, len(path.row)-path.base), (2, 1, 1))
        loss = -path.signs.float().sum(1)
        prof = path.profile(loss)
        self.assertEqual(prof.mean_change(), 0.)
        self.assertEqual(prof.step(), .5)
        reverse = projection_path(b, z, 1)
        prof = reverse.profile(reverse.signs.float().sum(1))
        self.assertEqual(prof.step(), 0.)
        self.assertEqual(prof.mean_change(), 4.)
        self.assertEqual(row_steps(b, z, 0.)[2].tolist(), [0., 0.])

    def test_transformer_writeback(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17021)
            for tied in (False, True):
                model = RosaTransformer(16, channels=8, n_layers=2, n_bits=2, max_seq_len=12,
                                        tie_qk=tied, rosa_factory=WitnessQKVRosa)
                opt = torch.optim.AdamW(model.parameters(), lr=.01)
                layer = model.blocks[-1].rosa
                x, y = torch.randint(16, (2, 3, 12))
                def ce():
                    return torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                             reduction='sum')
                old = snapshot(layer)
                ce().backward()
                opt.step()
                with torch.no_grad():
                    features, loss = objective(model, x, y, 'copy_lm4')
                    a, b = endpoints(layer, features, old)
                    path = projection_path(a, b, 2)
                    curve = path.profile(loss(path.values(layer.emb0, layer.emb1), path.row))
                    target = ce().item()+float(curve.delta.min()-curve.delta[-1])
                    steps = row_steps(a, b, curve.step())
                    if tied:
                        self.assertTrue(torch.equal(steps[0], steps[1]))
                    accept(layer, old, steps)
                    self.assertAlmostEqual(ce().item(), target, delta=3e-5)
                    c = endpoints(layer, features, old)[1]
                    self.assertTrue(torch.equal(c > 0, torch.lerp(a, b, steps[:, None, None]) > 0))

    def test_validation(self):
        z = torch.zeros((3, 1, 2, 4))
        for a, b, bits in [(z, z.double(), 1), (z[:2], z, 1), (z, z, 3), (z, z, 0),
                           (z, z+float('inf'), 4), (z, z+float('nan'), 4)]:
            with self.assertRaises(ValueError):
                projection_path(a, b, bits)
        check_path(z.transpose(2, 3), z.transpose(2, 3)+1., 2)
