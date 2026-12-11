"""Exotic cashflows in their quoted units, at zero rates."""

import numpy as np

CALENDAR_STRIKES = (-4., -2., 0., 2., 4., 6.)
MAX_LEVELS = (1.00, 1.10, 1.20, 1.30, 1.40)
MIN_LEVELS = (.70, .80, .90, 1.00, 1.10)
CONTRACTS = {"VIX calendar 3–4": ("Strike (VIX points)", "Price (VIX points)"),
             "Asian put / VIX maximum": ("Threshold / mean VIX forward", "Price (bp of SPX notional)"),
             "Asian put / VIX minimum": ("Threshold / mean VIX forward", "Price (bp of SPX notional)")}


def payoffs(paths, forward):
    """Yield the payoff and trigger for each contract and level.

    VIX is monitored at all four fixings. The Asian average uses the four
    contemporaneous SPX observations. Asian strike and initial SPX are one.
    """
    spread = 100.*(paths.v[:, 3]-paths.v[:, 2])
    for strike in CALENDAR_STRIKES:
        cash = np.maximum(spread-strike, 0.)
        yield "VIX calendar 3–4", strike, cash, cash > 0

    put = 1e4*np.maximum(1.-paths.x[:, :4].mean(axis=1), 0.)
    for name, levels, summary in (
        ("Asian put / VIX maximum", MAX_LEVELS, paths.v.max(axis=1)),
        ("Asian put / VIX minimum", MIN_LEVELS, paths.v.min(axis=1)),
    ):
        for threshold in levels:
            hit = summary >= threshold*forward
            yield name, threshold, put*hit, hit
