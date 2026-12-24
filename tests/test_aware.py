"""Path augmentation, mixed coordinates, held-out cuts and dual checks."""

from importlib.util import find_spec
import unittest

import numpy as np

from benchmark.aware_features import (LEVELS, augmented, barriers, feature_map, global_map,
                                      signature, state)
from benchmark.market import Grid
from benchmark.simulation import Paths

if find_spec("clarabel"):
    from benchmark.aware_folds import split
    from benchmark.sigmmd import Ball, solve
    from scipy import sparse


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.p = Paths(np.array([[.9, .8, 1., 1.1, 1.2], [1., 1.1, .9, .95, .98]]),
                       np.array([[.16, .25, .17, .18], [.18, .19, .23, .21]]))

    def test_restriction_to_original_alphabet(self):
        g, a = global_map(self.p, 3), augmented(self.p, 3)
        idx = np.arange(258)
        subset = np.r_[idx[:3], idx[6:42].reshape(6, 6)[:3, :3].ravel(),
                       idx[42:].reshape(6, 6, 6)[:3, :3, :3].ravel()]
        np.testing.assert_allclose(a[:, subset], g, atol=1e-12)
        d, h, l = state(self.p, .20)
        np.testing.assert_allclose(a[:, 3:6], np.column_stack([-d, 2*(h-1), 2*(l-1)]))

    def test_shuffle(self):
        # The two mixed words add to the terminal product, regardless of move order.
        sig = signature(np.array([[[1., 2.], [3., -1.]], [[0., 1.], [3., 0.]]]), 2)
        np.testing.assert_allclose(sig[:, 3]+sig[:, 4], sig[:, 0]*sig[:, 1])

    def test_trigger_convention_and_batches(self):
        gates = feature_map("oracle_mix", self.p, .2, ())
        np.testing.assert_array_equal(gates[:, 0], [1, 0])
        for method in ("soft3", "mixed3", "rbf", "rbf_aug"):
            part = Paths(self.p.x[:1], self.p.v[:1])
            np.testing.assert_allclose(feature_map(method, part, .2, (.8, 1.1)),
                                       feature_map(method, self.p, .2, (.8, 1.1))[:1], atol=1e-12)

    def test_aliases(self):
        grid = Grid((), (np.array([.14, .2, .26]),)*4, ())
        nodes = np.array(grid.vix)/.2
        for cut in barriers(grid, .2):
            for level in LEVELS.values():
                self.assertFalse(np.array_equal(nodes >= cut, nodes >= level))

    @unittest.skipUnless(find_spec("clarabel"), "install the sigmmd extra")
    def test_folds(self):
        nodes = np.array([[.62, .96, 1.37], [.73, 1., 1.4]])
        for _, cuts, held in split(nodes):
            for cut in cuts:
                for level in held:
                    self.assertFalse(np.array_equal(nodes >= cut, nodes >= level))

    @unittest.skipUnless(find_spec("clarabel"), "install the sigmmd extra")
    def test_dual_exposure(self):
        ball = Ball(np.array([[1., 0.]]), np.array([.4]), 0.)
        x, _, dual = solve(sparse.csr_matrix([[1., 1.]]), np.ones(1), ball,
                           np.array([1., 0.]), .1, return_dual=True)
        self.assertAlmostEqual(x[0], .3, places=7)
        self.assertAlmostEqual(abs(dual[0]), 1., places=7)
