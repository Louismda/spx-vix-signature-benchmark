"""Four monthly observations, zero rates. VIX is stored as a decimal."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Contract:
    levels: tuple
    selected: float  # Single level used by --bounds selected.
    filename: str
    xlabel: str = "Strike (VIX points)"
    ylabel: str = "Price (VIX points)"


CALENDAR = "VIX calendar 3–4"
ASIAN_MAX = "Asian put / VIX maximum"
ASIAN_MIN = "Asian put / VIX minimum"
MAX_CALL = "VIX maximum call"
MIN_PUT = "VIX minimum put"

BARRIER = "Threshold / mean VIX forward"
BASIS_POINTS = "Price (bp of SPX notional)"
CONTRACTS = {
    CALENDAR: Contract((-4, -2, 0, 2, 4, 6), 0, "vix_calendar_3_4"),
    ASIAN_MAX: Contract((1., 1.1, 1.2, 1.3, 1.4), 1.2, "asian_put_vix_maximum", BARRIER, BASIS_POINTS),
    ASIAN_MIN: Contract((.7, .8, .9, 1., 1.1), .9, "asian_put_vix_minimum", BARRIER, BASIS_POINTS),
    MAX_CALL: Contract((16, 20, 24, 28, 32), 24, "vix_maximum_call"),
    MIN_PUT: Contract((8, 12, 16, 20, 24), 16, "vix_minimum_put"),
}


def payoffs(paths, forward):
    """Yield product, level, cash and event indicator for each path."""
    high = paths.v.max(axis=1)
    low = paths.v.min(axis=1)
    average = paths.x[:, :4].mean(axis=1)
    asian_put = 10_000 * np.maximum(1 - average, 0)

    # A barrier event can occur even when the Asian put expires worthless.
    for name, extreme in ((ASIAN_MAX, high), (ASIAN_MIN, low)):
        for barrier in CONTRACTS[name].levels:
            hit = extreme >= barrier * forward
            yield name, barrier, asian_put * hit, hit

    # For vanilla and lookback options the event is positive intrinsic value.
    spread = paths.v[:, 3] - paths.v[:, 2]
    for name, underlying, sign in ((CALENDAR, spread, 1), (MAX_CALL, high, 1), (MIN_PUT, low, -1)):
        points = 100 * underlying
        for strike in CONTRACTS[name].levels:
            cash = np.maximum(sign * (points - strike), 0)
            yield name, strike, cash, cash > 0
