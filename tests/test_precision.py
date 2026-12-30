"""Check the estimator on paths with a known control coefficient."""

import unittest

import numpy as np

from benchmark.payoffs import CONTRACTS, MAX_CALL
from benchmark.precision import precision_checks
from benchmark.simulation import Paths


class PrecisionTests(unittest.TestCase):
    def test_out_of_sample_control_and_paired_gap(self):
        def sample(spots, slope):
            x = np.repeat(np.array(spots)[:, None], 5, axis=1)
            v = .30 + slope * (x[:, :4] - 1)
            return Paths(x, v)

        train = sample([.9, 1., 1.1], .1)
        test = sample([1., 1.1], .2)
        rows = list(precision_checks(train, test, test, .20))
        self.assertEqual(len(rows), sum(len(c.levels) for c in CONTRACTS.values()))
        row = next(r for r in rows if r["product"] == MAX_CALL and r["level"] == 24)
        self.assertAlmostEqual(row["control_beta"], 10)
        self.assertAlmostEqual(row["raw_price"], 7)
        self.assertAlmostEqual(row["adjusted_price"], 6.5)
        self.assertAlmostEqual(row["adjusted_se"], .5)
        self.assertEqual(row["paired_se"], 0)
        self.assertEqual(row["grid_minus_raw"], 0)
