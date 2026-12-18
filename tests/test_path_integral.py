"""Independent finite-step checks of integrated loss pullbacks."""
import unittest

import torch

from research.path_integral import mean_loss
from tests.test_projection_path import hard


class IntegralTests(unittest.TestCase):
    def test_splitting_ties(self):
        # A single address becomes readable after both crossings.
        # L = 1-max(t0,t1). Its directional derivatives need not be odd.
        a = torch.ones((3, 1, 2, 2), dtype=torch.float64)
        a[0, 0, 1] = -1
        b = torch.ones_like(a, requires_grad=True)
        for motion, target in [((1., -2.), -.5), ((-1., 2.), -.25), ((1., 1.), .25)]:
            db = torch.zeros_like(b)
            db[0, 0, 1] = torch.tensor(motion)
            tangent = (torch.zeros_like(a), db)
            loss = mean_loss(a, b, 2, lambda z, _: z[:, 0].double(), direction=tangent)
            self.assertEqual(loss.item(), .5)
            grad, = torch.autograd.grad(loss, b)
            self.assertAlmostEqual(float((grad*db).sum()), target)

    def test_independent_replay(self):
        gen = torch.Generator().manual_seed(107)
        a, b = torch.randn(2, 3, 1, 5, 4, dtype=torch.float64, generator=gen)
        weight = torch.randn(5, 4, dtype=torch.float64, generator=gen)

        def objective(z, i):
            return ((z*weight[i]).sum(1)+.25).square()

        def direct(x, y):
            mask = (x > 0) != (y > 0)
            knots = torch.cat([x.new_tensor([0., 1.]), x[mask]/(x[mask]-y[mask])]).sort().values
            total = 0.
            for t, u in zip(knots, knots[1:]):
                state = hard(torch.lerp(x, y, (t+u)/2).numpy(), 2)
                total += float((u-t)*objective(torch.from_numpy(state), torch.arange(5)).sum())
            return total

        value = mean_loss(a.requires_grad_(), b.requires_grad_(), 2, objective)
        da, db = torch.autograd.grad(value, (a, b))
        a, b = a.detach(), b.detach()
        self.assertAlmostEqual(value.item(), direct(a, b), places=11)
        for _ in range(3):
            x, y = torch.randn(2, *a.shape, dtype=a.dtype, generator=gen)
            h = 1.e-7
            fd = (direct(a+h*x, b+h*y)-direct(a-h*x, b-h*y))/(2*h)
            self.assertAlmostEqual(float((da*x+db*y).sum()), fd, delta=2.e-6)

    def test_flat(self):
        a = torch.ones(3, 1, 4, 2, requires_grad=True)
        b = a.detach().clone()
        loss = mean_loss(a, b, 1, lambda z, i: z.float().sum(1))
        self.assertEqual(loss.item(), 6.)
        self.assertEqual(torch.autograd.grad(loss, a)[0].abs().sum(), 0.)
        with self.assertRaises(ValueError):
            mean_loss(a, b*0, 1, lambda z, i: z.float().sum(1))
