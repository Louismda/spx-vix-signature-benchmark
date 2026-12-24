"""Independent last-step LP for the local signature calendar experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import SETTINGS, prepare_market
from .market import solve_lp
from .simulation import GENERATORS


def last_step(flow, strike, target=None, tolerance=0.):
    """Couple V3 and V4 separately at each S4, optionally bounding q34."""
    left = flow.blocks[2].sum(axis=0).T
    right = flow.blocks[3].sum(axis=2)
    s, i, j = np.nonzero((left[:, :, None] > 0) & (right[:, None, :] > 0))
    u, v = flow.grid.vix[2:]
    spread = 100*(v[j]-u[i])
    eq = np.vstack([np.arange(left.size)[:, None] == s*len(u)+i,
                    np.arange(right.size)[:, None] == s*len(v)+j]).astype(float)
    rhs = np.r_[left.ravel(), right.ravel()]
    cost = np.maximum(spread-strike, 0)
    extra = {}
    if target is not None:
        extra = dict(A_ub=np.stack([spread**2, -spread**2]),
                     b_ub=np.array([target, -target])+tolerance)
    return [sign*solve_lp(sign*cost, eq, rhs, **extra).fun for sign in (1, -1)]


def control(root, mode):
    rows = []
    for g, seed in zip(GENERATORS, np.random.SeedSequence(94732).spawn(len(GENERATORS))):
        folder = root/mode/g.family
        _, _, _, _, flow, _, _, _ = prepare_market(g, mode, seed)
        diagnostics = pd.read_csv(folder/"diagnostics.csv").set_index("kernel")
        windows = diagnostics.loc["windows"]
        if windows.minimum > 1e-8:
            raise RuntimeError("The three local targets must be jointly attainable")
        bounds = pd.read_csv(folder/"bounds.csv")
        prices = pd.read_csv(folder/"prices.csv")
        for row in bounds[bounds["product"].str.startswith("VIX") & (bounds.kernel == "windows")].itertuples():
            pair = prices[(prices["product"] == row.product) & (prices.level == row.level)].iloc[0]
            base = last_step(flow, row.level)
            exact = last_step(flow, row.level, windows.q34)
            band = last_step(flow, row.level, windows.q34, 200*windows.radius)
            error = np.max(np.abs(np.r_[base, exact, band]-np.array([
                pair.blocks_lo, pair.blocks_hi, pair.both_lo, pair.both_hi, row.lo, row.hi])))
            if error > 1e-6:
                raise RuntimeError(f"Last-step mismatch: {error}")
            rows.append(dict(generator=g.name, strike=row.level, early_lo=base[0], early_hi=base[1],
                             exact34_lo=exact[0], exact34_hi=exact[1], band34_lo=band[0],
                             band34_hi=band[1], q34_tolerance=200*windows.radius, max_error=error))
    pd.DataFrame(rows).to_csv(root/mode/"calendar_control.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("example/sigmmd"))
    args = parser.parse_args()
    for setting in SETTINGS:
        control(args.output, setting)
