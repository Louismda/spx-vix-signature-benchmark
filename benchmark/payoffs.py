"""Four monthly observations, zero rates. VIX is stored as a decimal."""

from dataclasses import dataclass

import numpy as np

from .simulation import V0


@dataclass(frozen=True)
class Contract:
    levels: tuple
    selected: float  # Single level used by --bounds selected.
    filename: str
    xlabel: str = "Barrier / mean VIX forward"
    ylabel: str = "Price (bp of SPX notional)"


ASIAN = "Asian put / VIX maximum"
LOOKBACK = "Lookback put / VIX maximum"
WEIGHTED = "SPX put weighted by maximum VIX"
CALL = "SPX call / VIX minimum"
DOUBLE = "SPX–VIX double lookback"

HIGH_BARRIERS = (1., 1.1, 1.2, 1.3, 1.4)
LOW_BARRIERS = (.7, .8, .9, 1., 1.1)
STRIKES = (.9, .95, 1., 1.05, 1.1)
CONTRACTS = {
    ASIAN: Contract(HIGH_BARRIERS, 1.2, "asian_put_vix_maximum"),
    LOOKBACK: Contract(HIGH_BARRIERS, 1.2, "lookback_put_vix_maximum"),
    WEIGHTED: Contract(STRIKES, 1., "weighted_spx_put", "SPX strike / initial spot"),
    CALL: Contract(LOW_BARRIERS, .9, "spx_call_vix_minimum"),
    DOUBLE: Contract(HIGH_BARRIERS, 1.2, "double_lookback"),
}


def payoffs(paths, forward, v0=V0):
    """Yield product, level, cash in bp and trigger (exercise for the weighted put)."""
    # Day 150 closes the final log contract. The options expire on day 120.
    spot = paths.x[:, :4]
    terminal = spot[:, -1]
    high = paths.v.max(axis=1)
    low = paths.v.min(axis=1)

    # SPX starts at one. Only the weighted put varies the SPX strike.
    asian_put = 10_000 * np.maximum(1 - spot.mean(axis=1), 0)
    lookback_put = 10_000 * np.maximum(1 - spot.min(axis=1), 0)
    call = 10_000 * np.maximum(terminal - 1, 0)

    for level in HIGH_BARRIERS:
        barrier = level * forward
        hit = high > barrier
        yield ASIAN, level, asian_put * hit, hit
        yield LOOKBACK, level, lookback_put * hit, hit

        # The excess is in decimal volatility, e.g. 0.30 - 0.24 = 0.06.
        excess = np.maximum(high - barrier, 0)
        yield DOUBLE, level, lookback_put * excess, hit

    for strike in STRIKES:
        put = 10_000 * np.maximum(strike - terminal, 0)
        yield WEIGHTED, strike, put * (high / v0), terminal < strike

    for level in LOW_BARRIERS:
        hit = low > level * forward
        yield CALL, level, call * hit, hit
