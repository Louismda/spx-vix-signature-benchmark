"""Separate Monte Carlo sampling noise from the effect of rounding to the grid."""

import numpy as np

from .market import standard_error
from .payoffs import payoffs


def precision_checks(train, test, grid_test, forward):
    """Use a training-only control variate and paired test paths for each option."""
    # At zero rates each normalized SPX fixing has expectation one.
    # Average the four fixings to obtain one control shared by all contracts.
    train_control = train.x[:, :4].mean(axis=1) - 1
    test_control = test.x[:, :4].mean(axis=1) - 1
    centered = train_control - train_control.mean()
    variance_sum = centered @ centered

    samples = (payoffs(paths, forward) for paths in (train, test, grid_test))
    for training, raw, mapped in zip(*samples, strict=True):
        product, level, cash, _ = raw
        train_cash = training[2]
        # Fit on independent paths so the test price stays unbiased for a fixed contract.
        beta = centered @ (train_cash - train_cash.mean()) / variance_sum if variance_sum else 0.
        adjusted = cash - beta * test_control

        # Pair before estimating the standard error. Both prices use the same shocks.
        gap = mapped[2] - cash
        yield dict(product=product, level=level, raw_price=cash.mean(),
                   raw_se=standard_error(cash), control_beta=beta,
                   adjusted_price=adjusted.mean(), adjusted_se=standard_error(adjusted),
                   grid_minus_raw=gap.mean(), paired_se=standard_error(gap))
