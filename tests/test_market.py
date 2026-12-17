"""Regression tests for the training-pair block selector."""
import unittest

import numpy as np
from scipy import sparse

from benchmark.market import Grid, empirical_pair, select_block_mass
from benchmark.simulation import Paths


class PairSelectionTests(unittest.TestCase):
    def test_same_marginals_opposite_dependence(self):
        # Both spot dates share the same two values. Hold all three one-date
        # margins fixed and vary only the dependence seen in training.
        x = np.array([.9, 1.1])
        grid = Grid((x, x), (np.array([.1, .3]),), ())
        ix, iv, iy = np.indices((2, 2, 2)).reshape(3, -1)
        layouts = [(ix, iv, iy, np.arange(8))]
        eq = sparse.csr_matrix(np.vstack((np.ones(8), ix, iv, iy)))
        rhs = np.array([1., .5, .5, .5])
        quotes = sparse.csr_matrix(ix.reshape(1, -1))
        for v in (grid.vix[0], grid.vix[0][::-1]):
            paths = Paths(np.column_stack((x, x[::-1])), v[:, None])
            fit = select_block_mass(eq, rhs, quotes, np.array([.5]), layouts, grid, paths)
            block = fit.reshape(2, 2, 2)
            np.testing.assert_allclose(block.sum(axis=2), empirical_pair(paths, grid, 0, 0))
            np.testing.assert_allclose(block.sum(axis=0).T, empirical_pair(paths, grid, 0, 1))
            self.assertAlmostEqual(block[0, 0].sum(), .5 if v[0] == .1 else 0.)
