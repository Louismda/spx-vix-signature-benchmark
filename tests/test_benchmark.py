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

    def test_lookbacks_use_all_fixings_in_vix_points(self):
        # Identical endpoints, different interior extremes.
        paths = Paths(np.ones((2, 5)), np.array([[.20, .31, .11, .20], [.20] * 4]))
        values = {(name, level): (cash, hit) for name, level, cash, hit in payoffs(paths, .20)}
        for name, strike, expected in (("VIX maximum call", 24, 7), ("VIX minimum put", 16, 5)):
            cash, hit = values[name, strike]
            np.testing.assert_allclose(cash, [expected, 0])
            np.testing.assert_array_equal(hit, [True, False])
            np.testing.assert_array_equal(values[name, 20][1], [True, False])

    def test_payoff_signs_units_and_barriers(self):
        paths = Paths(np.array([[.9, .9, .9, .9, 1.]]), np.array([[.16, .21, .22, .27]]))
        values = {(name, level): (cash[0], hit[0]) for name, level, cash, hit in payoffs(paths, .20)}
        self.assertAlmostEqual(values["VIX calendar 3–4", 2.][0], 3.)
        self.assertAlmostEqual(values["Asian put / VIX maximum", 1.20][0], 1_000.)
        self.assertAlmostEqual(values["Asian put / VIX minimum", .90][0], 0.)
        # Use the exact computed barrier to test inclusion at equality.
        equal = Paths(paths.x, np.array([[.20, .21, .22, .27]]))
        minimum = [cash[0] for name, level, cash, _ in payoffs(equal, .25)
                   if name == "Asian put / VIX minimum" and level == .80]
        self.assertAlmostEqual(minimum[0], 1_000.)


if __name__ == "__main__":
    unittest.main()
