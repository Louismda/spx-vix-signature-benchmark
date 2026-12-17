"""The smaller LP and the original history LP have the same endpoints."""
import unittest

import numpy as np
from scipy import sparse

from benchmark.bounds import compress
from benchmark.experiment import interval
from benchmark.laws import PathFlow
from benchmark.market import Grid


class BoundTests(unittest.TestCase):
    def test_merged_and_full_intervals(self):
        grid = Grid((np.array([1.]),)*5, (np.array([.15, .25]),)*4, ())
        flow = PathFlow((np.array([[[.5], [.5]]]),)*4, grid)
        eq, rhs = flow.equalities()
        v = grid.decode(flow.leaves).v
        cost = flow.objective(np.maximum(v[:, 3]-v[:, 2], 0))
        moments = [flow.increment_moment(j) for j in (2, 3)]
        reduced, totals, (objective, *scores) = compress(flow, eq, rhs, cost, *moments)
        self.assertLess(len(objective), len(cost))
        for k in range(3):
            full = sparse.vstack([eq]+[sparse.csr_matrix(x) for x in moments[:k]])
            small = sparse.vstack([reduced]+[sparse.csr_matrix(x) for x in scores[:k]])
            targets = [25., 35.][:k]
            np.testing.assert_allclose(interval(cost, full, np.r_[rhs, targets]),
                                       interval(objective, small, np.r_[totals, targets]), atol=1e-10)
