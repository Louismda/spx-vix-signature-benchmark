"""Separate feasible-anchor diagnostics from empirical Heston constraints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .aware import Market, SEEDS
from .bounds import compress
from .experiment import interval
from .sigmmd import Ball, solve


def diagnostic(m):
    f, mu = m.build("joint")
    ball = Ball.from_flow(m.flow, f, mu, m.ref)
    a, b = m.a, m.b
    minimum = ball.distance(solve(a, b, ball)[0])
    radius = minimum+.01*(ball.distance(m.ref)-minimum)
    point = solve(a, b, ball, reference=m.ref, radius=radius)[0]
    h, empirical = m.build("oracle_mix")
    for j, (key, (cost, hit, data)) in enumerate(m.targets.items()):
        for source in ("point", "train"):
            for count in (1, 2):
                ids = [j, j+2][:count]
                extras = h[ids]
                target = empirical[ids] if source == "train" else extras@point
                eq = sparse.vstack([a, sparse.csr_matrix(extras)], format="csr")
                rhs = np.r_[b, target]
                record = dict(**data, source=source, moments=count,
                              radius=radius, hit=target[0], cross=target[-1] if count==2 else np.nan)
                # Check the last requested moment with independent LPs before the cone.
                mat, totals, (score, trigger) = compress(m.flow, a, b, extras[-1], hit)
                if count == 2:
                    mat = sparse.vstack([mat, sparse.csr_matrix(trigger)])
                    totals = np.r_[totals, target[0]]
                lower, upper = interval(score, mat, totals)
                record.update(allowed_min=lower, allowed_max=upper)
                if not lower-1e-8 <= target[-1] <= upper+1e-8:
                    yield dict(record, status="outside blocks")
                    continue
                floor = ball.distance(solve(eq, rhs, ball)[0])
                record.update(floor=floor)
                if floor > radius+1e-8:
                    yield dict(record, status="outside ball")
                    continue
                x, y = [solve(eq, rhs, ball, cost=s*cost, radius=radius)[0] for s in (1, -1)]
                yield dict(record, status="feasible", lo=cost@x, hi=cost@y,
                           shrink=100*(1-cost@(y-x)/(data["base_hi"]-data["base_lo"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scratch/aware"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    market = Market(0, SEEDS[0], "research")
    for name in ("mixed", "soft3", "oracle_mix"):
        print("research", name, flush=True)
        rows = list(market.evaluate(name, *market.build(name), (.01,)))
        pd.DataFrame(rows).to_csv(args.output/f"research_{name}.csv", index=False)
    rows = list(diagnostic(market))
    pd.DataFrame(rows).to_csv(args.output/"diagnostic.csv", index=False)
