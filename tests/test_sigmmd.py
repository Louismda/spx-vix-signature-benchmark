"""An analytic two-state calendar and an independent check of the feature reduction."""
import unittest
from importlib.util import find_spec

import numpy as np

from benchmark.laws import PathFlow
from benchmark.market import Grid

if find_spec("clarabel"):
    from benchmark.sigmmd import Ball, embedding, solve


@unittest.skipUnless(find_spec("clarabel"), "install the sigmmd extra")
class SignatureBoundsTests(unittest.TestCase):
    def setUp(self):
        grid = Grid((np.array([1.]),)*5, (np.array([.15, .25]),)*4, ())
        self.flow = PathFlow((np.array([[[.5], [.5]]]),)*4, grid)
        self.eq, self.rhs = self.flow.equalities()
        self.ref = self.flow.law("stitching")
        self.paths = grid.decode(self.flow.leaves)
        self.phi = embedding(self.paths)
        self.f = np.array([self.flow.objective(col) for col in self.phi.T])

    def test_calendar_endpoints(self):
        # VV34 = 0.5 on a switch. Symmetry gives call price = 10 E[VV34].
        f = self.f[-1:]
        np.testing.assert_allclose(f, self.flow.increment_moment(3)[None, :]/200)
        ball = Ball.from_flow(self.flow, f, np.array([.2]), self.ref)
        x, _ = solve(self.eq, self.rhs, ball)
        self.assertLess(ball.distance(x), 1e-8)
        v = self.paths.v
        cost = self.flow.objective(100*np.maximum(v[:, 3]-v[:, 2], 0))
        for sign, expected in ((1, 1.5), (-1, 2.5)):
            x, _ = solve(self.eq, self.rhs, ball, sign*cost, .05)
            self.assertAlmostEqual(cost@x, expected, places=7)
        x, _ = solve(self.eq, self.rhs, ball, radius=.02, reference=self.ref)
        self.assertAlmostEqual(cost@x, 2.2, places=6)

    def test_reduction_preserves_norm(self):
        target = self.phi.mean(axis=0)+np.linspace(-.1, .1, self.f.shape[0])
        ball = Ball.from_flow(self.flow, self.f, target, self.ref)
        for method in ("stitching", "lag", "signature_state"):
            x = self.flow.law(method)
            mu = self.flow.terminal_mass(x)@self.phi
            self.assertAlmostEqual(np.linalg.norm(mu-target), ball.distance(x), places=11)
        low = Ball.from_flow(self.flow, self.f[:12], target[:12], self.ref)
        self.assertEqual(len(low.target), 0)
        with self.assertRaises(ValueError):
            solve(self.eq, self.rhs, low, self.f[-1], radius=0.)
