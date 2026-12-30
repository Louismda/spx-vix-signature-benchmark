"""Tests for the level-two signature, fixed-block geometry, and payoff units."""

import unittest

import numpy as np

from benchmark.laws import PathFlow, fit_moment, quote_range
from benchmark.market import Grid, make_blocks
from benchmark.payoffs import payoffs
from benchmark.signature import SPOT_SCALE, VIX_SCALE, tensor
from benchmark.simulation import Paths, V0


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        spot = tuple(np.array([1.]) for _ in range(5))
        vix = tuple(np.array([.15, .25]) for _ in range(4))
        grid = Grid(spot, vix, ())
        blocks = tuple(np.array([[[.5], [.5]]]) for _ in vix)
        self.flow = PathFlow(blocks, grid)

    def test_dimension_and_moment_constraint(self):
        flow = self.flow
        matrix, target = flow.equalities()
        self.assertEqual(flow.n-np.linalg.matrix_rank(matrix.toarray()), flow.dimension)
        lo, hi = quote_range(flow)
        fit, report = fit_moment(flow, lo+.35*(hi-lo))
        self.assertEqual(report["dimension"], flow.dimension-1)
        extended = np.vstack([matrix.toarray(), flow.increment_moment()])
        self.assertEqual(flow.n-np.linalg.matrix_rank(extended), report["dimension"])
        np.testing.assert_allclose(matrix@fit, target, atol=1e-10)
        self.assertAlmostEqual(flow.increment_moment()@fit, report["target"], places=8)

    def test_fixed_blocks_and_global_tensor(self):
        flow = self.flow
        means = []
        for method in ("stitching", "lag", "signature_state", "signature_moment"):
            mass = flow.terminal_mass(flow.law(method, beta=-.01))
            self.assertAlmostEqual(mass.sum(), 1.)
            blocks = make_blocks(flow.leaves, mass, flow.grid)
            np.testing.assert_allclose(blocks, flow.blocks, atol=1e-10)
            means.append(mass@tensor(flow.grid.decode(flow.leaves)))
        np.testing.assert_allclose(means, np.broadcast_to(means[0], (len(means), 4)), atol=1e-10)

    def test_tensor_on_one_axis_path(self):
        paths = Paths(np.array([[1.1, 1.2]]), np.array([[.25]]))
        dx0 = (1.1-1.)/SPOT_SCALE
        dx1 = (1.2-1.1)/SPOT_SCALE
        dv = (.25-V0)/VIX_SCALE
        expected = [[.5*(dx0+dx1)**2, dx0*dv, dx1*dv, .5*dv**2]]
        np.testing.assert_allclose(tensor(paths), expected)

    def test_five_hybrids(self):
        # The last SPX observation should not enter any option.
        paths = Paths(np.array([[1., .8, 1., .9, .1], [1., 1., 1., 1.1, .1]]),
                      np.array([[.2, .30, .21, .22], [.2, .3, .21, .22]]))
        values = {(name, level): cash for name, level, cash, _ in payoffs(paths, .20)}
        self.assertEqual(len(values), 25)
        np.testing.assert_allclose(values["Asian put / VIX maximum", 1.2], [750, 0])
        np.testing.assert_allclose(values["Lookback put / VIX maximum", 1.2], [2000, 0])
        np.testing.assert_allclose(values["SPX put weighted by maximum VIX", 1.], [1500, 0])
        np.testing.assert_allclose(values["SPX call / VIX minimum", .9], [0, 1000])
        np.testing.assert_allclose(values["SPX–VIX double lookback", 1.2], [120, 0])

    def test_strict_barriers(self):
        paths = Paths(np.array([[.8, .9, .9, 1.1, 1.]]), np.full((1, 4), .20))
        events = [hit[0] for name, level, _, hit in payoffs(paths, .20)
                  if level == 1 and name != "SPX put weighted by maximum VIX"]
        self.assertEqual(events, [False] * 4)


if __name__ == "__main__":
    unittest.main()
