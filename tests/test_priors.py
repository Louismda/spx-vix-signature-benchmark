"""Full tensor features, training isolation and projected flows."""
import unittest
from itertools import product
from math import factorial

import numpy as np

from benchmark.laws import PathFlow
from benchmark.market import Grid
from benchmark.priors import PRIOR_LABELS, features, fit_priors, words
from benchmark.signature import SPOT_SCALE
from benchmark.simulation import Paths


class PriorTests(unittest.TestCase):
    def test_chen_product_through_order_four(self):
        # T, then V, then T with unit increments. SV and VS stay zero.
        row = np.array([[1., .30, 1.]])
        sig = dict(zip(words(4), features(row, 4)[0], strict=True))
        self.assertEqual(len(sig), 121)
        for k in range(1, 5):
            self.assertAlmostEqual(sig["T"*k], 2**k/factorial(k))
            self.assertAlmostEqual(sig["V"*k], 1/factorial(k))
        self.assertAlmostEqual(sig["TVT"], 1.)
        self.assertAlmostEqual(sig["TTVT"], .5)
        self.assertAlmostEqual(sig["VTV"], 0.)
        moved = features(np.array([[np.exp(SPOT_SCALE), .30, 1.]]), 4)[0]
        self.assertAlmostEqual(moved[words(4).index("SV")], 1.)
        self.assertAlmostEqual(moved[words(4).index("VS")], -1.)
        np.testing.assert_allclose(features(row, 2), features(row, 4)[:, :13])

    def setUp(self):
        self.grid = Grid((np.array([1.]),)*5, (np.array([.15, .25]),)*4, ())
        v = np.array(list(product([.15, .25], repeat=4)) + [[.15]*4, [.25]*4]*5)
        self.paths = Paths(np.ones((len(v), 5)), v)

    def test_no_future_observations(self):
        fit = fit_priors(self.paths)
        self.assertEqual(PRIOR_LABELS, {"signature_prior": "Signature prior"})
        self.assertEqual(fit["signature_prior"][1].theta.shape, (40,))
        other = Paths(self.paths.x.copy(), self.paths.v.copy())
        other.x[:, 2:] *= 1.01
        other.v[:, 2:] = other.v[::-1, 2:]
        changed = fit_priors(other)
        for name in PRIOR_LABELS:
            np.testing.assert_allclose(fit[name][1].theta, changed[name][1].theta)

    def test_projected_laws(self):
        flow = PathFlow((np.array([[[.5], [.5]]]),)*4, self.grid)
        eq, rhs = flow.equalities()
        for name, priors in fit_priors(self.paths).items():
            with self.subTest(name=name):
                fit = flow.law(name, priors=priors)
                np.testing.assert_allclose(eq@fit, rhs, atol=1e-10)
                self.assertAlmostEqual(flow.terminal_mass(fit).sum(), 1.)
                self.assertFalse(np.allclose(fit, flow.law("stitching")))
