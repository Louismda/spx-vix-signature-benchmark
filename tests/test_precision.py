"""Check the estimator on paths with a known control coefficient."""

import unittest

import numpy as np

from benchmark.payoffs import CONTRACTS, WEIGHTED
from benchmark.precision import precision_checks
from benchmark.simulation import Paths


class PrecisionTests(unittest.TestCase):
    def test_out_of_sample_control_and_paired_gap(self):
        def sample(spots, vix):
            x = np.repeat(np.array(spots)[:, None], 5, axis=1)
            return Paths(x, np.full((len(spots), 4), vix))

        train = sample([.9, 1., 1.1], .20)
        test = sample([1., 1.1], .30)
        rows = list(precision_checks(train, test, test, .20))
        self.assertEqual(len(rows), sum(len(c.levels) for c in CONTRACTS.values()))
        row = next(r for r in rows if r["product"] == WEIGHTED and r["level"] == 1.1)
        self.assertAlmostEqual(row["control_beta"], -10_000)
        self.assertAlmostEqual(row["raw_price"], 750)
        self.assertAlmostEqual(row["adjusted_price"], 1250)
        self.assertAlmostEqual(row["adjusted_se"], 250)
        self.assertEqual(row["paired_se"], 0)
        self.assertEqual(row["grid_minus_raw"], 0)
